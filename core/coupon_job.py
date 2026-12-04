"""Posts com cupom: cupons novos do canal oficial do ML -> produtos elegíveis -> fila.

Roda logo depois de uma ingestão (``core/coupon_ingest.py``) que trouxe cupom
novo. Para cada cupom ``ativo``, com link e ainda não processado:

  1. ``MercadoLivreAdapter.list_offers(link)`` (ml_service ``GET /lista``): os
     produtos da lista do bit.ly são os elegíveis ao cupom;
  2. fica só com ``price_now >= min_purchase`` e anexa o cupom à oferta (a
     legenda mostra o preço ESTIMADO com "~", ver ``services.caption``);
  3. nicho: a classificação do projeto (``MarketingAgent.niche_for``, keywords
     do nicho no título); senão a categoria do cupom (``CATEGORY_NICHES``);
     sem nicho com canal, pula;
  4. fluxo normal (``_process_offer``: histórico, cooldown, score do ML, canal,
     link de afiliado) e quase duplicados, até COUPON_MAX_POSTS_PER_COUPON
     posts por cupom; com COUPON_REQUIRE_APPROVAL, vão para aprovação.

Se o ml_service falhar, o cupom fica para a próxima rodada.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from datetime import UTC, datetime

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import MlCoupon
from models.offer import Offer
from services.dedup import find_near_duplicate
from services.marketplaces.base import MarketplaceError
from services.marketplaces.mercadolivre import MercadoLivreAdapter
from services.price_history import record_observations

LIST_LIMIT = 40

# Categoria do cupom (texto do canal, sem acento e minúsculo) -> nicho de
# config/niches.py. Casa por palavra/trecho contido; o primeiro que casar vale.
CATEGORY_NICHES: tuple[tuple[str, str], ...] = (
    ("eletrodomestico", "eletrodomesticos"),
    ("tecnologia", "tecnologia"),
    ("informatica", "tecnologia"),
    ("celular", "tecnologia"),
    ("eletronico", "tecnologia"),
    ("games", "tecnologia"),
    ("cozinha", "cozinha"),
    ("casa", "casa"),
    ("moveis", "casa"),
    ("decoracao", "casa"),
    ("moda", "moda"),
    ("calcado", "moda"),
    ("roupa", "moda"),
    ("beleza", "beleza"),
    ("cuidado pessoal", "beleza"),
    ("pet", "pet"),
    ("fitness", "fitness"),
    ("esporte", "esporte"),
    ("ferramenta", "ferramentas"),
    ("construcao", "ferramentas"),
    ("automotivo", "automotivo"),
    ("veiculo", "automotivo"),
    ("bebe", "infantil"),
    ("brinquedo", "infantil"),
    ("infantil", "infantil"),
    ("saude", "saude"),
)


def _normalize(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", plain.lower()).strip()


def niche_from_category(category: str | None) -> str | None:
    """Nicho (com canal configurado) da categoria do cupom, ou None."""
    if not category:
        return None
    text = _normalize(category)
    for key, niche in CATEGORY_NICHES:
        if key in text and niche in settings.telegram_channels:
            return niche
    return None


def with_ml_coupon(offer: Offer, coupon: MlCoupon) -> Offer:
    valid_until = coupon.valid_until if coupon.valid_until.tzinfo else coupon.valid_until.replace(tzinfo=UTC)
    return replace(
        offer,
        coupon_code=coupon.code,
        coupon_min_value=coupon.min_purchase,
        coupon_valid_until=valid_until,
        coupon_kind=coupon.kind,
        coupon_value=coupon.value,
        coupon_max_discount=coupon.max_discount,
    )


class CouponJob:
    def __init__(self, agent) -> None:
        self.agent = agent

    def _adapter(self) -> MercadoLivreAdapter | None:
        adapter = self.agent.adapters.get("mercadolivre")
        return adapter if isinstance(adapter, MercadoLivreAdapter) else None

    def niche_for(self, offer: Offer, coupon: MlCoupon) -> str | None:
        return self.agent.niche_for(offer) or niche_from_category(coupon.category)

    @staticmethod
    async def pending(now: datetime) -> list[MlCoupon]:
        async with AsyncSession(engine) as session:
            return list((await session.execute(
                select(MlCoupon).where(
                    MlCoupon.status == "ativo",
                    MlCoupon.link.is_not(None),
                    MlCoupon.posts_checked_at.is_(None),
                    MlCoupon.valid_until > now,
                ).order_by(MlCoupon.id)
            )).scalars().all())

    @staticmethod
    async def _mark_checked(coupon_id: int, now: datetime) -> None:
        async with AsyncSession(engine) as session:
            row = await session.get(MlCoupon, coupon_id)
            if row is not None:
                row.posts_checked_at = now
                await session.commit()

    async def run(self, _new_ids: list[int] | None = None, now: datetime | None = None) -> int:
        """Processa todos os cupons pendentes (os novos e os que falharam antes). Devolve posts criados."""
        now = now or datetime.now(UTC)
        if not settings.coupons_enabled:
            return 0
        adapter = self._adapter()
        if adapter is None:
            logger.warning("Cupons do ML: sem ML_SERVICE_URL não há como listar os produtos; nada feito")
            return 0
        total = 0
        for coupon in await self.pending(now):
            try:
                offers = await adapter.list_offers(coupon.link or "", limit=LIST_LIMIT)
            except MarketplaceError as exc:
                logger.error(f"Cupom {coupon.code}: falha ao listar os produtos ({exc}); tento na próxima rodada")
                continue
            total += await self.process_coupon(coupon, offers, now)
            await self._mark_checked(int(coupon.id), now)
        return total

    async def process_coupon(self, coupon: MlCoupon, offers: list[Offer], now: datetime) -> int:
        from core.agent import score_offer

        niches = {(o.source, o.item_id): self.niche_for(o, coupon) for o in offers}
        await record_observations(offers, now=now, niches=niches)

        eligible = [o for o in offers if o.price_now is not None and o.price_now >= coupon.min_purchase]
        eligible.sort(key=score_offer, reverse=True)
        logger.info(f"🎟️ Cupom {coupon.code}: {len(eligible)} de {len(offers)} produto(s) atingem a compra mínima")

        created = 0
        seen: dict[str, list[tuple[str, str, str]]] = {}
        for offer in eligible:
            if created >= settings.coupon_max_posts_per_coupon:
                break
            niche = niches.get((offer.source, offer.item_id))
            if niche is None:
                logger.info(f"🎟️ [SKIP] Sem nicho com canal: {offer.title}")
                continue
            if niche not in seen:
                seen[niche] = await self.agent._recent_titles(niche, now)
            others = [t for src, item, t in seen[niche] if (src, item) != (offer.source, offer.item_id)]
            dup = find_near_duplicate(offer.title, others, settings.near_duplicate_threshold)
            if dup:
                logger.info(f"🎟️ [SKIP] Quase duplicado ({dup[1]:.2f}) de '{dup[0][:60]}': {offer.title}")
                continue
            try:
                ok = await self.agent._process_offer(
                    with_ml_coupon(offer, coupon), niche, now=now,
                    require_approval=settings.coupon_require_approval,
                )
            except Exception as exc:  # noqa: BLE001 - uma oferta não derruba o cupom
                logger.error(f"🎟️ Erro ao processar {offer.title} com o cupom {coupon.code}: {exc}")
                continue
            if ok:
                created += 1
                seen[niche].append((offer.source, offer.item_id, offer.title))
        logger.info(f"🎟️ Cupom {coupon.code}: {created} post(s) criado(s)")
        return created
