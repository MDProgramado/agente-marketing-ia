"""Busca e publicação sob demanda, pedidas pelo operador (ferramentas MCP search_offers e publish_offers).

O servidor MCP roda no container do Hermes, sem as chaves da Shopee, do
ml_service e do bot. Ele grava um ``OnDemandRequest`` e espera; este job, no
processo do agente, executa o pedido e grava o resultado (core/operator.py lê).

Busca (``search``): usa os mesmos filtros do ciclo (desconto mínimo da Shopee,
AMS no adapter, score mínimo), descarta grupos bloqueados por dedup/cooldown e
guarda as melhores ofertas em ``on_demand_offer`` por 2 horas, com id "b<n>".
Nada é publicado.

Publicação (``publish``): cada id válido passa pelo fluxo normal
(``_process_for_groups``: link de afiliado próprio por grupo, legenda,
aprovação, fila do Telegram e item do WhatsApp). Os limites diários continuam
no scheduler e no envio do WhatsApp.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import random
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from loguru import logger
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import CATEGORIES, category_for_title, reclassify, resolve_category
from config.settings import engine, settings
from core.operator import OFFER_TTL, public_offer_id
from models.db import OnDemandOffer, OnDemandRequest
from models.offer import Offer
from services.marketplaces.base import MarketplaceError
from services.price_history import record_observations

if TYPE_CHECKING:
    from core.agent import MarketingAgent

POLL_SECONDS = 3.0
SOURCES = ("shopee", "mercadolivre")
SEARCH_LIMIT = 20  # resultados pedidos ao marketplace por busca


def _utc(dt: datetime | None) -> datetime | None:
    if dt is None or dt.tzinfo is not None:
        return dt
    return dt.replace(tzinfo=UTC)


def offer_to_json(offer: Offer) -> str:
    data = {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in dataclasses.asdict(offer).items()}
    return json.dumps(data, ensure_ascii=False)


_DATETIME_FIELDS = frozenset(
    f.name for f in dataclasses.fields(Offer) if "datetime" in str(f.type)
)


def offer_from_json(raw: str) -> Offer:
    data = json.loads(raw)
    for name in _DATETIME_FIELDS:
        if data.get(name):
            data[name] = datetime.fromisoformat(data[name])
    return Offer(**data)


class OnDemandJob:
    def __init__(self, agent: MarketingAgent):
        self.agent = agent

    # --- laço ---
    async def run_loop(self) -> None:
        recovered = False
        while True:
            try:
                if not recovered:
                    await self.recover_interrupted()
                    recovered = True
                while await self.tick():
                    pass
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - o laço não pode morrer
                logger.error(f"Busca sob demanda: erro no laço: {type(exc).__name__}: {exc}")
            await asyncio.sleep(POLL_SECONDS)

    @staticmethod
    async def recover_interrupted() -> int:
        """Pedido em ``running`` quando o agente parou: vira erro (o MCP não espera mais por ele)."""
        async with AsyncSession(engine) as session:
            result = await session.execute(
                update(OnDemandRequest).where(OnDemandRequest.status == "running")
                .values(status="error", error="o agente reiniciou no meio do pedido", finished_at=datetime.now(UTC))
            )
            await session.commit()
        return result.rowcount or 0

    async def tick(self, now: datetime | None = None) -> bool:
        """Executa o pedido mais antigo na fila. Retorna True se havia um."""
        async with AsyncSession(engine) as session:
            request = (await session.execute(
                select(OnDemandRequest).where(OnDemandRequest.status == "queued")
                .order_by(OnDemandRequest.id).limit(1)
            )).scalars().first()
            if request is None:
                return False
            request_id, kind, args = request.id, request.kind, json.loads(request.args or "{}")
            claimed = await session.execute(
                update(OnDemandRequest)
                .where(OnDemandRequest.id == request.id, OnDemandRequest.status == "queued")
                .values(status="running")
            )
            await session.commit()
            if claimed.rowcount != 1:
                return True  # o MCP desistiu dele (expired) entre a leitura e o claim
        now = now or datetime.now(UTC)
        try:
            if kind == "search":
                result = await self.search(request_id, args, now)
            elif kind == "publish":
                result = await self.publish(args, now)
            else:
                raise ValueError(f"tipo de pedido desconhecido: {kind!r}")
            status, error = "done", ""
        except Exception as exc:  # noqa: BLE001 - o erro volta ao operador
            logger.error(f"Busca sob demanda: pedido {request_id} falhou: {type(exc).__name__}: {exc}")
            result, status, error = {}, "error", f"{type(exc).__name__}: {str(exc)[:200]}"
        async with AsyncSession(engine) as session:
            await session.execute(
                update(OnDemandRequest).where(OnDemandRequest.id == request_id).values(
                    status=status, error=error, result=json.dumps(result, ensure_ascii=False, default=str),
                    finished_at=datetime.now(UTC),
                )
            )
            await session.commit()
        return True

    # --- busca ---
    async def _fetch(self, source: str, category: str | None, query: str) -> list[Offer]:
        adapter = self.agent.adapters.get(source)
        if source == "mercadolivre":
            if adapter is None or not hasattr(adapter, "search_category"):
                raise MarketplaceError("ml_service não configurado (ML_SERVICE_URL)", code="sem_ml_service")
            if category is not None:
                ids = CATEGORIES[category].ml
                if not ids:
                    raise MarketplaceError(f"a categoria {category} não tem id no Mercado Livre", code="sem_id")
                return await adapter.search_category(random.choice(ids), limit=SEARCH_LIMIT)
            return await adapter.search_offers(query, limit=SEARCH_LIMIT)
        if category is not None:
            keywords = CATEGORIES[category].shopee
            if not keywords:
                raise MarketplaceError(f"a categoria {category} não tem keyword na Shopee", code="sem_keyword")
            return await adapter.search_offers(random.choice(keywords), limit=SEARCH_LIMIT)
        return await adapter.search_offers(query, limit=SEARCH_LIMIT)

    async def search(self, request_id: int, args: dict[str, Any], now: datetime) -> dict[str, Any]:
        from core.agent import min_score_for, score_offer

        query, limit = str(args["query"]), int(args["limit"])
        sources = SOURCES if args["source"] == "ambos" else (args["source"],)
        category = resolve_category(query)
        channels = settings.telegram_channels
        # Termo livre: se o título não diz a categoria ("Fritadeira Oven 12L" na
        # busca "air fryer"), vale a do próprio termo, quando ele aponta uma.
        query_category = None if category else category_for_title(query, channels)
        discarded: dict[str, int] = {}
        notes: list[str] = []

        def drop(reason: str) -> None:
            discarded[reason] = discarded.get(reason, 0) + 1

        candidates: list[tuple[int, Offer, str, list[str]]] = []
        seen: set[tuple[str, str]] = set()
        for source in sources:
            try:
                offers = await self._fetch(source, category, query)
            except MarketplaceError as exc:
                notes.append(f"{source}: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001 - uma fonte com erro não derruba a outra
                logger.error(f"Busca sob demanda: {source} falhou: {type(exc).__name__}: {exc}")
                notes.append(f"{source}: erro {type(exc).__name__}")
                continue
            # Como no ciclo: todo resultado vira observação de preço antes dos filtros.
            niches = {(o.source, o.item_id): category or category_for_title(o.title, channels) for o in offers}
            await record_observations(offers, now=now, niches=niches)
            offers = self.agent._min_discount(offers, source)
            for offer in offers:
                key = (offer.source, offer.item_id)
                if key in seen:
                    continue
                seen.add(key)
                # 5) O fluxo normal recusaria: não oferecer o que não pode ser publicado.
                if not offer.image or not offer.link_product:
                    drop("sem imagem ou sem link do produto")
                    continue
                score = score_offer(offer)
                if score < min_score_for(offer):
                    drop("score abaixo do mínimo")
                    continue
                final = (reclassify(category, offer.title, channels) if category
                         else category_for_title(offer.title, channels) or query_category)
                if final is None:
                    drop("sem categoria pelo título")
                    continue
                groups = [g for g in self.agent.target_groups(final, offer)
                          if await self.agent._check_memory(offer, g, now) is None]
                if not groups:
                    drop("sem grupo livre (sem canal, já na fila ou em cooldown)")
                    continue
                candidates.append((score, offer, final, groups))

        candidates.sort(key=lambda c: c[0], reverse=True)
        items = []
        async with AsyncSession(engine) as session:
            for score, offer, final, groups in candidates[:limit]:
                row = OnDemandOffer(
                    request_id=request_id, offer=offer_to_json(offer), category=final,
                    groups=json.dumps(groups), score=score, created_at=now, expires_at=now + OFFER_TTL,
                )
                session.add(row)
                await session.flush()
                items.append({
                    "id": public_offer_id(row.id), "title": offer.title[:120], "price": offer.price_now,
                    "discount_pct": offer.discount_pct, "rating": offer.rating, "score": score,
                    "source": offer.source, "category": final, "groups": groups,
                })
            await session.commit()
        logger.info(f"🔍 Busca sob demanda '{query}' ({args['source']}): {len(items)} oferta(s) guardada(s)")
        return {
            "offers": items, "category": category, "expires_in_hours": OFFER_TTL.total_seconds() / 3600,
            "discarded": discarded, "notes": notes,
        }

    # --- publicação ---
    async def publish(self, args: dict[str, Any], now: datetime) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for public_id in args["ids"]:
            row_id = int(public_id[1:])
            async with AsyncSession(engine) as session:
                row = await session.get(OnDemandOffer, row_id)
                if row is None:
                    out[public_id] = {"error": "oferta não encontrada"}
                    continue
                if _utc(row.expires_at) <= now:
                    out[public_id] = {"error": "a busca venceu (mais de 2 horas); busque de novo"}
                    continue
                if row.published_at is not None:
                    out[public_id] = {"error": "oferta já publicada por outro pedido"}
                    continue
                offer, category = offer_from_json(row.offer), row.category
                # Reserva a oferta antes de publicar: dois pedidos com o mesmo id
                # (mesmo em dois processos) não publicam duas vezes.
                claimed = await session.execute(
                    update(OnDemandOffer)
                    .where(OnDemandOffer.id == row_id, OnDemandOffer.published_at.is_(None))
                    .values(published_at=now)
                )
                await session.commit()
                if claimed.rowcount != 1:
                    out[public_id] = {"error": "oferta já publicada por outro pedido"}
                    continue
            results = []
            try:
                current, note = await self._current(offer)
                if current is None:
                    out[public_id] = {"title": offer.title[:120], "error": note}
                    continue
                results = await self.agent._process_for_groups(current, category, now=now, curated=False)
            finally:
                if not any(r.ok for r in results):  # nada saiu: a oferta continua disponível
                    async with AsyncSession(engine) as session:
                        await session.execute(
                            update(OnDemandOffer).where(OnDemandOffer.id == row_id).values(published_at=None)
                        )
                        await session.commit()
            out[public_id] = {
                "title": offer.title[:120],
                "price": current.price_now,
                "price_note": note,
                "groups": [{"group": r.group, "post_id": r.post_id, "reason": r.reason} for r in results]
                or [{"group": None, "post_id": None, "reason": self.agent.last_skip_reason or "sem grupo"}],
            }
        logger.info(f"📤 Publicação sob demanda: {', '.join(args['ids'])}")
        return {"results": out}

    async def _current(self, offer: Offer) -> tuple[Offer | None, str]:
        """A oferta com o preço de agora, ou (None, motivo) para não publicar.

        A busca pode ter até 2 horas. Na Shopee o item é consultado de novo; se o
        preço subiu, não publica (o operador escolheu por aquele preço). O ML não
        consulta item por id: publica o preço da busca e avisa.
        """
        adapter = self.agent.adapters.get(offer.source)
        if offer.source != "shopee" or not offer.shop_id or adapter is None:
            return offer, "preço da busca, não reconferido"
        try:
            fresh = await adapter.get_offer(offer.item_id, offer.shop_id)
        except Exception as exc:  # noqa: BLE001 - sem conferir, não publica
            logger.warning(f"Publicação sob demanda: não conferi o preço de {offer.item_id}: {type(exc).__name__}")
            return None, f"não consegui conferir o preço atual ({type(exc).__name__}); tente de novo"
        if fresh.price_now is None or (offer.price_now is not None and fresh.price_now > offer.price_now + 0.005):
            was = f"R$ {offer.price_now:.2f}" if offer.price_now is not None else "?"
            now_ = f"R$ {fresh.price_now:.2f}" if fresh.price_now is not None else "sem preço"
            return None, f"o preço mudou de {was} para {now_}; busque de novo"
        return fresh, "preço conferido agora"
