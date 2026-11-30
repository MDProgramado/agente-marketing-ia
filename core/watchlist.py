"""Watchlist diária de preços: dá base ao histórico mesmo sem nova busca.

Uma vez por dia, na hora local WATCHLIST_HOUR (fora da janela de postagem):

1. escolhe itens distintos de ``price_history`` vistos nos últimos
   WATCHLIST_DAYS, priorizando os observados há mais tempo (rodízio: quem a
   watchlist acabou de consultar vai para o fim da fila) e, no empate, os com
   mais observações, até WATCHLIST_MAX_ITEMS_PER_RUN;
2. consulta o preço atual por id em cada fonte (``get_offers_by_ids``). Fonte
   sem suporte ou sem adapter configurado é pulada; erro em uma fonte (após
   retry) é contado em core/health e não afeta as outras;
3. grava as observações e passa pelo MESMO fluxo do agente
   (``_process_offer``) só as ofertas com queda real, respeitando cooldown,
   o filtro de quase duplicados do nicho e MAX_POSTS_PER_CYCLE. Os posts ficam pendentes e saem quando a janela de
   postagem abrir;
4. retenção: apaga observações com mais de PRICE_HISTORY_RETENTION_DAYS.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from loguru import logger
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_fixed

from config.settings import engine, settings
from core.health import record_marketplace_result
from models.db import AppState, PriceHistory
from services.dedup import find_near_duplicate
from services.marketplaces.base import MarketplaceError
from services.price_history import delete_older_than, local_day, record_observations

if TYPE_CHECKING:  # pragma: no cover
    from core.agent import MarketingAgent

STATE_KEY = "watchlist_last_day"
RETRY_ATTEMPTS = 3
RETRY_WAIT = 5  # segundos entre tentativas (zerado nos testes)


@dataclass
class WatchlistResult:
    checked: int = 0
    posted: int = 0
    skipped_sources: list[str] = field(default_factory=list)
    failed_sources: list[str] = field(default_factory=list)
    deleted: int = 0


class WatchlistJob:
    def __init__(self, agent: MarketingAgent):
        self.agent = agent

    async def due(self, now: datetime) -> bool:
        local = now.astimezone(ZoneInfo(settings.timezone))
        if local.hour != settings.watchlist_hour:
            return False
        async with AsyncSession(engine) as session:
            row = await session.get(AppState, STATE_KEY)
        return row is None or row.value != local_day(now)

    async def _mark_done(self, now: datetime) -> None:
        async with AsyncSession(engine) as session:
            row = await session.get(AppState, STATE_KEY)
            if row is None:
                session.add(AppState(key=STATE_KEY, value=local_day(now)))
            else:
                row.value, row.updated_at = local_day(now), now
            await session.commit()

    @staticmethod
    async def candidates(now: datetime) -> list[tuple[str, str, str | None]]:
        """[(fonte, item, nicho)]: observados há mais tempo primeiro; no empate, mais observações."""
        start = (date.fromisoformat(local_day(now)) - timedelta(days=settings.watchlist_days)).isoformat()
        async with AsyncSession(engine) as session:
            rows = (await session.execute(
                select(
                    PriceHistory.source,
                    PriceHistory.product_id,
                    func.max(PriceHistory.niche),
                    func.count(PriceHistory.id).label("n"),
                    func.min(PriceHistory.day).label("first"),
                )
                .where(PriceHistory.day >= start)
                .group_by(PriceHistory.source, PriceHistory.product_id)
                .order_by(func.max(PriceHistory.day), func.count(PriceHistory.id).desc())
                .limit(settings.watchlist_max_items_per_run)
            )).all()
        return [(src, item, niche) for src, item, niche, _, _ in rows]

    async def _fetch(self, adapter, ids: list[str]):
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(MarketplaceError),
            stop=stop_after_attempt(RETRY_ATTEMPTS),
            wait=wait_fixed(RETRY_WAIT),
            reraise=True,
        ):
            with attempt:
                return await adapter.get_offers_by_ids(ids)
        return []  # pragma: no cover

    async def run_once(self, now: datetime | None = None) -> WatchlistResult:
        now = now or datetime.now(UTC)
        result = WatchlistResult()
        by_source: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
        for source, item, niche in await self.candidates(now):
            by_source[source].append((item, niche))

        adapters = self.agent.adapters
        recent: dict[str, list[tuple[str, str, str]]] = {}
        for source, items in by_source.items():
            adapter = adapters.get(source)
            if adapter is None:
                logger.info(f"Watchlist: sem adapter configurado para {source}; pulando")
                result.skipped_sources.append(source)
                continue
            ids = [item for item, _ in items]
            try:
                offers = await self._fetch(adapter, ids)
            except NotImplementedError:
                logger.info(f"Watchlist: {source} não consulta itens por id; pulando")
                result.skipped_sources.append(source)
                continue
            except Exception as exc:  # noqa: BLE001 - uma fonte não derruba as outras
                logger.error(f"Watchlist: {source} falhou: {exc}")
                result.failed_sources.append(source)
                await record_marketplace_result(source, ok=False, error=f"watchlist: {exc}")
                continue
            await record_marketplace_result(source, ok=True)
            result.checked += len(offers)
            niches = {(source, item): niche for item, niche in items}
            await record_observations(offers, now=now, niches=niches)

            for offer in offers:
                if result.posted >= settings.max_posts_per_cycle:
                    break
                niche = niches.get((source, offer.item_id)) or self.agent.niche_for(offer)
                if not niche:
                    continue
                evaluated = await self.agent._apply_price_reference(offer, now)
                if evaluated.price_ref_type != "own_history":
                    continue  # só queda real entra pela watchlist
                if niche not in recent:
                    recent[niche] = await self.agent._recent_titles(niche, now)
                others = [t for src, item, t in recent[niche] if (src, item) != (offer.source, offer.item_id)]
                dup = find_near_duplicate(offer.title, others, settings.near_duplicate_threshold)
                if dup:
                    logger.info(f"[SKIP] Watchlist: quase duplicado ({dup[1]:.2f}) de '{dup[0][:60]}': {offer.title}")
                    continue
                try:
                    if await self.agent._process_offer(offer, niche, now=now):
                        result.posted += 1
                        recent[niche].append((offer.source, offer.item_id, offer.title))
                except Exception as exc:  # noqa: BLE001
                    logger.error(f"Watchlist: erro ao processar {offer.title}: {exc}")

        result.deleted = await delete_older_than(settings.price_history_retention_days, now)
        logger.info(
            f"👀 Watchlist: {result.checked} itens consultados, {result.posted} agendado(s), "
            f"{result.deleted} observação(ões) antigas apagadas"
        )
        return result

    async def run_if_due(self, now: datetime | None = None) -> WatchlistResult | None:
        now = now or datetime.now(UTC)
        if not await self.due(now):
            return None
        await self._mark_done(now)  # antes de rodar: uma falha não repete no mesmo dia
        return await self.run_once(now)

    async def run_loop(self, check_seconds: int = 600) -> None:
        while True:
            try:
                await self.run_if_due()
            except Exception as exc:  # noqa: BLE001 - nunca derruba o agente
                logger.error(f"Watchlist: erro inesperado: {exc}")
            await asyncio.sleep(check_seconds)
