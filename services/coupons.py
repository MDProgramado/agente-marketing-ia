"""Cupons: a ÚNICA fonte de código de cupom nos posts é a tabela ``coupon``.

O LLM nunca vê nem escreve código de cupom (a copy é sanitizada em
``services.caption``). Aqui ficam o cadastro validado e a escolha do cupom
mais específico ainda válido para uma oferta.
"""
from __future__ import annotations

import re
from dataclasses import replace
from datetime import UTC, datetime

from sqlalchemy import or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from models.db import Coupon
from models.offer import SOURCES, Offer

CODE_RE = re.compile(r"^[A-Z0-9][A-Z0-9_-]{2,29}$")
COUPON_STATUSES = ("active", "pending_review", "rejected")


def normalize_code(code: str) -> str:
    """Valida e normaliza o código (maiúsculas, 3-30 caracteres, A-Z 0-9 _ -)."""
    value = (code or "").strip().upper()
    if not CODE_RE.match(value):
        raise ValueError("código de cupom inválido: use 3-30 caracteres A-Z, 0-9, _ ou -")
    return value


async def add_coupon(
    code: str,
    valid_until: datetime,
    *,
    source: str = "shopee",
    min_value: float | None = None,
    description: str = "",
    niche: str | None = None,
    item_id: str | None = None,
    now: datetime | None = None,
    status: str = "active",
) -> Coupon:
    """Cadastra um cupom. Recusa validade no passado ou sem fuso horário.

    ``status="pending_review"`` para cupons de origem não confiável (Hermes/MCP):
    só entram em post depois de aprovados pelo admin (``review_coupon``).
    """
    if status not in COUPON_STATUSES:
        raise ValueError(f"status inválido: {status!r}")
    if source not in SOURCES:
        raise ValueError(f"source inválido: {source!r}")
    if valid_until.tzinfo is None:
        raise ValueError("valid_until precisa ter fuso horário")
    if valid_until <= (now or datetime.now(UTC)):
        raise ValueError("valid_until precisa estar no futuro")
    if min_value is not None and min_value < 0:
        raise ValueError("min_value negativo")
    coupon = Coupon(
        code=normalize_code(code),
        valid_until=valid_until.astimezone(UTC),
        source=source,
        min_value=min_value,
        description=description.strip()[:200],
        niche=niche or None,
        item_id=item_id or None,
        status=status,
    )
    async with AsyncSession(engine) as session:
        session.add(coupon)
        await session.commit()
        await session.refresh(coupon)
    return coupon


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


async def find_coupon(offer: Offer, niche: str | None, now: datetime | None = None) -> Coupon | None:
    """Cupom ativo e válido mais específico (item > nicho > global) para a oferta.

    Ignora cupons cujo valor mínimo é maior que o preço atual.
    """
    now = now or datetime.now(UTC)
    async with AsyncSession(engine) as session:
        rows = (await session.execute(
            select(Coupon).where(
                Coupon.active.is_(True),
                Coupon.status == "active",
                Coupon.source == offer.source,
                Coupon.valid_until > now,
                or_(Coupon.item_id.is_(None), Coupon.item_id == offer.item_id),
                or_(Coupon.niche.is_(None), Coupon.niche == niche),
            )
        )).scalars().all()

    def rank(c: Coupon) -> tuple[int, datetime]:
        specificity = 2 if c.item_id else (1 if c.niche else 0)
        return specificity, _aware(c.valid_until)

    usable = [
        c for c in rows
        if _aware(c.valid_until) > now
        and (c.min_value is None or offer.price_now is None or offer.price_now >= c.min_value)
    ]
    return max(usable, key=rank) if usable else None


def with_coupon(offer: Offer, coupon: Coupon | None) -> Offer:
    """Cópia da oferta com o cupom do banco aplicado (ou a oferta original)."""
    if coupon is None:
        return offer
    return replace(
        offer,
        coupon_code=coupon.code,
        coupon_min_value=coupon.min_value,
        coupon_valid_until=_aware(coupon.valid_until),
    )


async def pending_coupons() -> list[Coupon]:
    async with AsyncSession(engine) as session:
        return list((await session.execute(
            select(Coupon).where(Coupon.status == "pending_review").order_by(Coupon.id)
        )).scalars().all())


async def review_coupon(coupon_id: int, approve: bool) -> str:
    """pending_review → active (aprovado) ou rejected. Retorna resultado curto."""
    async with AsyncSession(engine) as session:
        coupon = await session.get(Coupon, coupon_id)
        if coupon is None:
            return "não existe"
        if coupon.status != "pending_review":
            return f"não está pendente ({coupon.status})"
        coupon.status = "active" if approve else "rejected"
        await session.commit()
    return "ok"
