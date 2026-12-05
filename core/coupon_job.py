"""Posts com cupom: cupons novos do canal oficial do ML -> produtos elegíveis -> fila.

Roda logo depois de uma ingestão (``core/coupon_ingest.py``) que trouxe cupom
novo. Para cada cupom ``ativo``, com link e ainda não processado:

  1. ``MercadoLivreAdapter.list_offers(link)`` (ml_service ``GET /lista``): os
     produtos da lista do bit.ly são os elegíveis ao cupom;
  2. fica só com ``price_now >= min_purchase`` e anexa o cupom à oferta (a
     legenda mostra o preço ESTIMADO com "~", ver ``services.caption``);
     critério próprio no lugar do score normal do ML (a página de campanha
     não traz nota nem vendas, e o score daria 0-15): desconto efetivo
     (``effective_discount``) >= COUPON_MIN_EFFECTIVE_DISCOUNT e, se houver
     nota, nota >= COUPON_MIN_RATING; ordem: maior desconto efetivo primeiro;
  3. nicho: a classificação do projeto (``MarketingAgent.niche_for``, keywords
     do nicho no título); senão a categoria do cupom (``CATEGORY_NICHES``);
     sem nicho com canal, pula;
  4. fluxo normal (``_process_offer``: histórico, cooldown, score do ML, canal,
     link de afiliado) e quase duplicados, até COUPON_MAX_POSTS_PER_COUPON
     posts por cupom; com COUPON_REQUIRE_APPROVAL, vão para aprovação.

Roda a cada rodada da ingestão. Falha transitória (ml_service fora, timeout,
link de afiliado que não saiu) deixa o cupom pendente, com nova tentativa
depois de RETRY_MINUTES. Falha permanente (link que o ml_service recusa) dá o
cupom por resolvido, sem posts.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import MlCoupon
from models.offer import Offer
from services.dedup import find_near_duplicate
from services.marketplaces.base import MarketplaceError
from services.marketplaces.mercadolivre import MercadoLivreAdapter
from services.ml_coupons import estimated_price
from services.price_history import record_observations

LIST_LIMIT = 40
RETRY_MINUTES = 10
# Erros do ml_service em GET /lista que não melhoram tentando de novo.
PERMANENT_LIST_ERRORS = frozenset({"url_invalida", "parametros_invalidos"})
# Motivos de skip do agente que são falha transitória (vale tentar de novo).
TRANSIENT_SKIPS = ("o marketplace recusou o link de afiliado", "erro ao preparar o post")

# Categoria do cupom (texto do canal, sem acento e minúsculo) -> nicho de
# config/niches.py. Casa por trecho contido; o primeiro que casar vale.
#
# Categorias amplas do canal (Tecnologia, Tech, Eletrônicos e Tecnologia,
# Indústria e comércio, Casa & Decor, Móveis, Brinquedos e Bebês) ficam FORA de
# propósito: a lista mistura produtos de vários nichos e o agente decide pelo
# título de cada produto (``MarketingAgent.niche_for``).
CATEGORY_NICHES: tuple[tuple[str, str], ...] = (
    ("eletrodomestico", "eletrodomesticos"),
    ("beleza", "beleza"),
    ("cuidado pessoal", "beleza"),
    ("moda", "moda"),
    ("calcado", "moda"),
    ("roupa", "moda"),
    ("saude", "saude"),
    ("acessorios para veiculos", "automotivo"),
    ("automotivo", "automotivo"),
    ("pet", "pet"),
    ("cozinha", "cozinha"),
    ("fitness", "fitness"),
    ("esporte", "esporte"),
    ("ferramenta", "ferramentas"),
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


def effective_discount(offer: Offer) -> Decimal | None:
    """Desconto efetivo em %: ``1 - preço_estimado_com_cupom / referência``.

    Referência: o preço anterior do marketplace (``price_ref`` do tipo
    ``was``) quando for maior que o atual; senão, o preço atual. None se a
    oferta não tem preço ou cupom do canal.
    """
    if not offer.price_now or offer.coupon_kind is None or offer.coupon_value is None:
        return None
    now = Decimal(str(offer.price_now))
    ref = now
    if offer.price_ref_type == "was" and offer.price_ref is not None and offer.price_ref > offer.price_now:
        ref = Decimal(str(offer.price_ref))
    estimate = estimated_price(now, offer.coupon_kind, offer.coupon_value, offer.coupon_max_discount)
    return (1 - estimate / ref) * 100


def coupon_skip_reason(offer: Offer, discount: Decimal | None) -> str | None:
    """Por que a oferta (já com o cupom) não vira post; None se passa."""
    minimum = settings.coupon_min_effective_discount
    if discount is None or discount < Decimal(str(minimum)):
        shown = "?" if discount is None else f"{discount:.0f}"
        return f"desconto efetivo {shown}% < {minimum:g}%"
    if offer.rating is not None and offer.rating < settings.coupon_min_rating:
        return f"nota {offer.rating:.1f} < {settings.coupon_min_rating:.1f}"
    return None


@dataclass
class CouponOutcome:
    created: int = 0
    transient: int = 0  # ofertas que falharam por motivo transitório


class CouponJob:
    def __init__(self, agent) -> None:
        self.agent = agent
        # Próxima tentativa por cupom (em memória: reinício do agente tenta logo).
        self._retry_at: dict[int, datetime] = {}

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
                    MlCoupon.valid_until > now.astimezone(UTC),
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
            coupon_id = int(coupon.id)
            if self._retry_at.get(coupon_id, now) > now:
                continue
            try:
                offers = await adapter.list_offers(coupon.link or "", limit=LIST_LIMIT)
            except MarketplaceError as exc:
                if exc.code in PERMANENT_LIST_ERRORS:
                    logger.error(f"Cupom {coupon.code}: o ml_service recusou o link ({exc}); cupom sem posts")
                    await self._mark_checked(coupon_id, now)
                else:
                    self._retry_later(coupon_id, now, f"falha ao listar os produtos ({exc})", coupon.code)
                continue
            outcome = await self.process_coupon(coupon, offers, now)
            total += outcome.created
            if outcome.created == 0 and outcome.transient:
                self._retry_later(coupon_id, now, f"{outcome.transient} oferta(s) falharam", coupon.code)
                continue
            self._retry_at.pop(coupon_id, None)
            await self._mark_checked(coupon_id, now)
        return total

    def _retry_later(self, coupon_id: int, now: datetime, reason: str, code: str) -> None:
        self._retry_at[coupon_id] = now + timedelta(minutes=RETRY_MINUTES)
        logger.error(f"Cupom {code}: {reason}; nova tentativa em {RETRY_MINUTES} min")

    async def process_coupon(self, coupon: MlCoupon, offers: list[Offer], now: datetime) -> CouponOutcome:
        niches = {(o.source, o.item_id): self.niche_for(o, coupon) for o in offers}
        await record_observations(offers, now=now, niches=niches)

        eligible = [o for o in offers if o.price_now is not None and o.price_now >= coupon.min_purchase]
        logger.info(f"🎟️ Cupom {coupon.code}: {len(eligible)} de {len(offers)} produto(s) atingem a compra mínima")
        candidates: list[tuple[Decimal, Offer]] = []
        for offer in eligible:
            with_coupon = with_ml_coupon(offer, coupon)
            discount = effective_discount(with_coupon)
            reason = coupon_skip_reason(with_coupon, discount)
            if reason:
                logger.info(f"🎟️ [SKIP] {reason}: {offer.title}")
                continue
            candidates.append((discount, with_coupon))
        candidates.sort(key=lambda pair: pair[0], reverse=True)  # estável: empate mantém a ordem da lista

        outcome = CouponOutcome()
        seen: dict[str, list[tuple[str, str, str]]] = {}
        for _, offer in candidates:
            if outcome.created >= settings.coupon_max_posts_per_coupon:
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
                # curated: o score normal do ML não vale aqui (critério próprio acima).
                ok = await self.agent._process_offer(
                    offer, niche, now=now, curated=True,
                    require_approval=settings.coupon_require_approval,
                )
            except Exception as exc:  # noqa: BLE001 - uma oferta não derruba o cupom
                logger.error(f"🎟️ Erro ao processar {offer.title} com o cupom {coupon.code}: {exc}")
                outcome.transient += 1
                continue
            if ok:
                outcome.created += 1
                seen[niche].append((offer.source, offer.item_id, offer.title))
            elif (self.agent.last_skip_reason or "").startswith(TRANSIENT_SKIPS):
                outcome.transient += 1
        logger.info(f"🎟️ Cupom {coupon.code}: {outcome.created} post(s) criado(s)")
        return outcome
