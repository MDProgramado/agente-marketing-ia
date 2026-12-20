"""Estoque de ofertas por grupo: buscar em lote, publicar aos poucos (CICLO_MODO=estoque).

Ciclo de busca (``run_cycle``, a cada CYCLE_INTERVAL_HOURS):
  * os grupos com canal são ordenados pelo estoque em relação à meta do dia
    (o mais atrasado primeiro; empate: o que está há mais tempo sem busca). Na
    frente de todos, os que estão há mais de GROUP_MAX_HOURS_WITHOUT_SEARCH sem
    busca (ou nunca buscaram), do mais antigo para o mais novo;
  * o primeiro sempre recebe até SEARCHES_PER_CYCLE buscas; os seguintes, só
    enquanto o estoque deles estiver abaixo da meta (ou se estiverem há tempo
    demais sem busca) e sobrar orçamento (MAX_SEARCHES_PER_CYCLE no ciclo inteiro);
  * as buscas do grupo alternam, em cada fonte, as buscas próprias dele
    (GROUP_SEARCHES, que começam) e as das categorias que levam a ele, cada lista
    no seu rodízio persistente (core/rotation.py); as fontes de DISCOVERY_SOURCES
    também se alternam;
  * cada busca grava o histórico de preço e aplica os filtros do ciclo (desconto
    mínimo e AMS da Shopee, Full do ML, score mínimo), o reclassify pelo título
    (nas buscas próprias, também ``group_search_category``: título claramente de
    pet ou de bebê vai para o grupo desse público) e o dedup/cooldown por grupo.
    A oferta aprovada vira candidata (uma linha por oferta e grupo de destino,
    que pode não ser o grupo da busca), sem link de afiliado nem legenda.

Publicação (``publish_tick``, laço próprio a cada STOCK_TICK_SECONDS):
  * para cada grupo, o intervalo é o tempo que falta na janela dividido pelos
    posts que faltam para a meta; quando chega a vez, sai a melhor candidata
    válida (maior score), pelo fluxo normal (``_process_for_groups``: dedup de
    novo, link de afiliado, legenda, Telegram e item do WhatsApp);
  * enquanto o grupo tiver post pendente no Telegram, não cria outro (o
    scheduler ainda respeita MAX_POSTS_PER_CHANNEL_PER_DAY e
    MIN_MINUTES_BETWEEN_POSTS);
  * na Shopee o preço é conferido de novo antes de publicar (core/price_check.py);
  * falha passageira (conferência de preço, link de afiliado ou preparo do post)
    não descarta a candidata: o grupo espera RETRY_DELAY e tenta de novo. Depois
    de MAX_FAILURES falhas seguidas da mesma candidata, ela sai do estoque.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from loguru import logger
from sqlalchemy import func, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import (
    CATEGORIES,
    GROUP_SEARCH_RULES,
    GROUPS,
    SEARCH_RULES,
    SearchRule,
    group_search_category,
    reclassify,
)
from config.settings import engine, settings
from core import rotation
from core.health import record_marketplace_result
from core.on_demand import offer_from_json, offer_to_json
from core.operator import STOCK_SEARCH_PREFIX, stock_target, target_posts_since
from core.price_check import current_offer
from core.scheduler import FLASH
from core.window import in_posting_window, window_end, window_start
from models.db import AppState, ScheduledPost, StockCandidate
from models.offer import Offer
from services.marketplaces.base import MarketplaceError
from services.price_history import record_observations

if TYPE_CHECKING:
    from core.agent import MarketingAgent

CANDIDATE = "candidate"
# Resultados por busca que cada marketplace aceita.
MAX_RESULTS = {"shopee": 50, "mercadolivre": 100}
# Candidatas testadas por grupo numa rodada (as barradas são descartadas).
MAX_TRIES = 5
# Falha passageira: o grupo espera RETRY_DELAY; a candidata sai depois de MAX_FAILURES seguidas.
RETRY_DELAY = timedelta(minutes=5)
MAX_FAILURES = 3
# app_state: quando o estoque criou o último post do grupo.
LAST_POST_PREFIX = "stock_last_post:"
# app_state: início do último ciclo de busca (fora do dry-run).
LAST_CYCLE_KEY = "stock_last_cycle"


def _last_use(rules: list[SearchRule], used: dict[str, datetime]) -> datetime:
    """Uso mais recente de uma lista de buscas (nunca usada: ``rotation.NEVER``)."""
    return max((used.get(r.query, rotation.NEVER) for r in rules), default=rotation.NEVER)


def _utc(dt: datetime | None) -> datetime | None:
    if dt is None or dt.tzinfo is not None:
        return dt
    return dt.replace(tzinfo=UTC)


async def _read_times(prefix: str) -> dict[str, datetime]:
    async with AsyncSession(engine) as session:
        rows = (await session.execute(select(AppState).where(AppState.key.startswith(prefix)))).scalars().all()
    out = {}
    for row in rows:
        try:
            out[row.key[len(prefix):]] = _utc(datetime.fromisoformat(row.value))
        except ValueError:
            continue
    return out


async def _read_time(key: str) -> datetime | None:
    async with AsyncSession(engine) as session:
        row = await session.get(AppState, key)
    if row is None:
        return None
    try:
        return _utc(datetime.fromisoformat(row.value))
    except ValueError:
        return None


async def _write_time(key: str, when: datetime) -> None:
    async with AsyncSession(engine) as session:
        row = await session.get(AppState, key)
        if row is None:
            session.add(AppState(key=key, value=when.isoformat(), updated_at=when))
        else:
            row.value, row.updated_at = when.isoformat(), when
        await session.commit()


class StockJob:
    def __init__(self, agent: MarketingAgent):
        self.agent = agent
        self._retry_at: dict[str, datetime] = {}  # grupo → quando tentar de novo depois de falha passageira
        self._failures: Counter[int] = Counter()  # candidata → falhas passageiras seguidas

    # --- grupos e regras ---
    def categories_for(self, group: str) -> list[str]:
        """Categorias ativas que levam ao grupo (pelos grupos padrão)."""
        active = self.agent.active_categories()
        return [key for key, cat in CATEGORIES.items() if group in cat.groups and key in active]

    def own_rules(self, group: str, source: str) -> list[SearchRule]:
        """Buscas próprias do grupo (GROUP_SEARCHES) na fonte, se a categoria-base estiver ativa."""
        categories = set(self.categories_for(group))
        return [r for r in GROUP_SEARCH_RULES.get(group, ()) if r.source == source and r.category in categories]

    def category_rules(self, group: str, source: str) -> list[SearchRule]:
        """Buscas das categorias que levam ao grupo, menos as que já são buscas próprias dele."""
        categories = set(self.categories_for(group))
        own = {r.query for r in self.own_rules(group, source)}
        return [r for r in SEARCH_RULES if r.source == source and r.category in categories and r.query not in own]

    def rules_for(self, group: str, source: str) -> list[SearchRule]:
        return self.own_rules(group, source) + self.category_rules(group, source)

    def sources_for(self, group: str) -> list[str]:
        """Fontes de DISCOVERY_SOURCES com busca para o grupo, na ordem configurada."""
        return [s for s in settings.discovery_sources if self.rules_for(group, s) and self._adapter(s) is not None]

    def _adapter(self, source: str):
        if source == "shopee":
            return self.agent.marketplace
        adapter = self.agent.adapters.get(source)
        return adapter if adapter is not None and hasattr(adapter, "search_category") else None

    @staticmethod
    async def stock_counts(now: datetime) -> dict[str, int]:
        async with AsyncSession(engine) as session:
            rows = (await session.execute(
                select(StockCandidate.group, func.count(StockCandidate.id))
                .where(StockCandidate.status == CANDIDATE, StockCandidate.expires_at > now)
                .group_by(StockCandidate.group)
            )).all()
        return dict(rows)

    @staticmethod
    async def expire(now: datetime) -> int:
        async with AsyncSession(engine) as session:
            result = await session.execute(
                update(StockCandidate)
                .where(StockCandidate.status == CANDIDATE, StockCandidate.expires_at <= now)
                .values(status="expired", updated_at=now)
            )
            await session.commit()
        return result.rowcount or 0

    # --- ciclo de busca ---
    async def run_cycle(self, dry_run: bool = False, now: datetime | None = None) -> int:
        """Enche o estoque dos grupos mais atrasados. Retorna quantas candidatas novas entraram."""
        now = now or datetime.now(UTC)
        if not dry_run:
            await self.expire(now)
        groups = [g for g in GROUPS if g in settings.telegram_channels]
        without = [g for g in groups if not self.sources_for(g)]
        if without:
            logger.info(f"📦 Sem busca ativa para {without} (sem categoria com canal ou sem fonte): ficam de fora")
        groups = [g for g in groups if g not in without]
        if not groups:
            logger.warning("📦 Nenhum grupo com canal tem categoria para buscar")
            return 0
        stock = await self.stock_counts(now)
        last = await _read_times(STOCK_SEARCH_PREFIX)
        previous = await _read_time(LAST_CYCLE_KEY)
        order = list(GROUPS)
        limit = timedelta(hours=settings.group_max_hours_without_search)

        def overdue(group: str) -> bool:
            when = last.get(group, rotation.NEVER)
            # Quem buscou no ciclo anterior não está atrasado: com CYCLE_INTERVAL_HOURS maior ou
            # igual ao limite, todos estariam em todo ciclo, e a meta deixaria de decidir.
            return now - when > limit and (previous is None or when < previous)

        def priority(group: str) -> tuple:
            ratio, when = stock.get(group, 0) / stock_target(group), last.get(group, rotation.NEVER)
            # Garantia mínima: os que estão há tempo demais sem busca vêm antes, do mais antigo.
            return (0, when, ratio, order.index(group)) if overdue(group) else (1, ratio, when, order.index(group))

        groups.sort(key=priority)
        used: dict[str, dict[str, datetime]] = {}
        searched: set[tuple[str, str]] = set()  # (fonte, busca) já feitas neste ciclo, por qualquer grupo
        budget, total = settings.max_searches_per_cycle, 0
        for index, group in enumerate(groups):
            if budget <= 0:
                break
            if index > 0 and not overdue(group) and stock.get(group, 0) >= stock_target(group):
                continue  # o primeiro sempre busca; os outros, só se precisarem
            if overdue(group) and group in last:
                logger.info(f"📦 Grupo {group} sem busca há mais de {settings.group_max_hours_without_search} h: "
                            "passa na frente")
            searches, added = await self._fill(
                group, min(settings.searches_per_cycle, budget), used, searched, now, dry_run,
            )
            budget -= searches
            total += sum(added.values())
            stock = await self.stock_counts(now) if not dry_run else stock
            elsewhere = sum(added.values()) - added[group]
            logger.info(f"📦 Grupo {group}: {searches} buscas, {added[group]} candidatas novas, "
                        f"estoque {stock.get(group, 0)}" + (f"; +{elsewhere} para outros grupos" if elsewhere else ""))
            if not dry_run:
                await _write_time(f"{STOCK_SEARCH_PREFIX}{group}", now)
        if not dry_run:
            await _write_time(LAST_CYCLE_KEY, now)
        return total

    async def _fill(
        self, group: str, searches: int, used: dict[str, dict[str, datetime]], searched: set[tuple[str, str]],
        now: datetime, dry_run: bool,
    ) -> tuple[int, Counter[str]]:
        """Até ``searches`` buscas do grupo. Retorna (buscas feitas, candidatas novas por grupo de destino)."""
        sources = self.sources_for(group)
        for source in sources:
            if source not in used:
                used[source] = await rotation.load(source, now)
        pools = {s: (self.own_rules(group, s), self.category_rules(group, s)) for s in sources}
        # Começa pela fonte que o grupo usou há mais tempo (empate: a ordem de DISCOVERY_SOURCES).
        sources.sort(key=lambda s: _last_use([*pools[s][0], *pools[s][1]], used[s]))
        turns: dict[str, int] = {}  # por fonte: quantas buscas já foram, a partir da lista que começa
        done, added = 0, Counter()
        for turn in range(searches):
            # A fonte da vez; se ela não tiver busca nova neste ciclo, a seguinte.
            picked = next(
                ((source, rule) for k in range(len(sources))
                 for source in (sources[(turn + k) % len(sources)],)
                 for rule in (self._next_rule(source, pools[source], used[source], searched, turns),)
                 if rule is not None),
                None,
            )
            if picked is None:
                break  # nada novo para buscar neste ciclo
            source, rule = picked
            searched.add((source, rule.query))
            previous = used[source].get(rule.query)
            used[source][rule.query] = now
            when = previous.astimezone(ZoneInfo(settings.timezone)).strftime("%d/%m %H:%M") if previous else "nunca"
            label = f"busca do {group}" if rule.group else rule.category
            logger.info(f"🔁 Rodízio: {label} / {rule.query} (última vez: {when})")
            if not dry_run:
                await rotation.mark(source, rule.query, now)  # antes: uma busca que falha também passa a vez
            done += 1
            added += await self._search(source, rule, now, dry_run)
        return done, added

    @staticmethod
    def _next_rule(
        source: str, pools: tuple[list[SearchRule], list[SearchRule]], used: dict[str, datetime],
        searched: set[tuple[str, str]], turns: dict[str, int],
    ) -> SearchRule | None:
        """A próxima busca da fonte: alterna as próprias do grupo e as das categorias, sem repetir no ciclo."""
        own_all, others_all = pools
        if source not in turns:
            # Começa pela lista usada há mais tempo (empate: as próprias). Assim a alternância
            # continua de um ciclo para o outro mesmo com uma busca por ciclo.
            turns[source] = 0 if _last_use(own_all, used) <= _last_use(others_all, used) else 1
        own = [r for r in own_all if (source, r.query) not in searched]
        others = [r for r in others_all if (source, r.query) not in searched]
        if not own and not others:
            return None
        use_own = bool(own) and (not others or turns[source] % 2 == 0)
        turns[source] += 1
        return rotation.oldest(own, used) if use_own else rotation.choose(others, used)

    async def _search(self, source: str, rule: SearchRule, now: datetime, dry_run: bool) -> Counter[str]:
        from core.agent import min_score_for, score_offer

        adapter = self._adapter(source)
        limit = min(settings.search_results_per_query, MAX_RESULTS.get(source, 50))
        try:
            if source == "mercadolivre":
                offers = await adapter.search_category(rule.query, limit=limit)
            else:
                offers = await adapter.search_offers(rule.query, limit=limit)
        except MarketplaceError as exc:
            logger.error(f"Falha ao buscar ofertas ({source}): {exc}")
            await record_marketplace_result(source, ok=False, error=str(exc), code=exc.code)
            return Counter()
        await record_marketplace_result(source, ok=True)
        if not dry_run:
            # Todo resultado vira observação de preço ANTES de qualquer filtro.
            await record_observations(offers, niche=rule.category, now=now)
        logger.info(f"🔎 {len(offers)} produtos encontrados em '{rule.query}' ({source})")
        offers = self.agent._min_discount(offers, source)
        added: Counter[str] = Counter()
        channels = settings.telegram_channels
        for offer in offers:
            score = score_offer(offer)
            if score < min_score_for(offer) or not offer.image or not offer.link_product:
                continue
            if rule.group:
                category = group_search_category(rule.group, rule.category, offer.title, channels)
            else:
                category = reclassify(rule.category, offer.title, channels)
            groups = self.agent.target_groups(category, offer)
            if not groups:
                continue
            priced = await self.agent._apply_price_reference(offer, now)
            for group in groups:
                if await self.agent._check_memory(priced, group, now):
                    continue
                if await self._add(offer, category, group, score, now, dry_run):
                    added[group] += 1
        return added

    @staticmethod
    async def _add(offer: Offer, category: str, group: str, score: int, now: datetime, dry_run: bool) -> bool:
        """Grava a candidata. A mesma oferta já no estoque do grupo é renovada (não conta como nova)."""
        if dry_run:
            logger.info(f"[DRY-RUN] Estoque de {group}: {offer.title} (score {score}, {category})")
            return True
        expires = now + timedelta(hours=settings.estoque_ttl_hours)
        async with AsyncSession(engine) as session:
            row = (await session.execute(
                select(StockCandidate).where(
                    StockCandidate.source == offer.source, StockCandidate.item_id == offer.item_id,
                    StockCandidate.group == group, StockCandidate.status == CANDIDATE,
                )
            )).scalars().first()
            new = row is None
            if new:
                row = StockCandidate(source=offer.source, item_id=offer.item_id, group=group, created_at=now,
                                     category=category, offer="", expires_at=expires)
            row.offer, row.category, row.score, row.price = offer_to_json(offer), category, score, offer.price_now
            row.updated_at, row.expires_at = now, expires
            session.add(row)
            await session.commit()
        return new

    # --- publicação ---
    async def publish_tick(self, now: datetime | None = None) -> int:
        """Uma rodada: no máximo um post novo por grupo. Retorna quantos foram criados."""
        now = now or datetime.now(UTC)
        await self.expire(now)
        start, end, tz = settings.posting_hours_start, settings.posting_hours_end, settings.timezone
        if not in_posting_window(now, start, end, tz):
            return 0
        left = window_end(now, start, end, tz) - now
        last = await _read_times(LAST_POST_PREFIX)
        created = 0
        for group in [g for g in GROUPS if g in settings.telegram_channels]:
            if await self._publish_group(group, left, last.get(group), now):
                created += 1
        return created

    @staticmethod
    async def _today(channel: str, now: datetime) -> tuple[int, int, int]:
        """(saíram nesta janela, aguardando aprovação, pendentes) dos posts normais do canal.

        A meta conta desde o início da janela (não da meia-noite): numa janela que
        vira a noite, os posts de antes e de depois da meia-noite somam na mesma meta.
        """
        since = window_start(now, settings.posting_hours_start, settings.posting_hours_end, settings.timezone)
        regular = (ScheduledPost.destination == "telegram", ScheduledPost.channel_id == channel,
                   ScheduledPost.deal_kind != FLASH)
        async with AsyncSession(engine) as session:
            sent = (await session.execute(select(func.count(ScheduledPost.id)).where(
                *target_posts_since(since), ScheduledPost.channel_id == channel,
            ))).scalar() or 0
            waiting = (await session.execute(select(func.count(ScheduledPost.id)).where(
                *regular, ScheduledPost.status == "awaiting_approval", ScheduledPost.created_at >= since,
            ))).scalar() or 0
            pending = (await session.execute(select(func.count(ScheduledPost.id)).where(
                *regular, ScheduledPost.status.in_(("pending", "draft")),
            ))).scalar() or 0
        return sent, waiting, pending

    async def _publish_group(self, group: str, left: timedelta, last: datetime | None, now: datetime) -> bool:
        if now < self._retry_at.get(group, rotation.NEVER):
            return False  # falha passageira há pouco: espera RETRY_DELAY
        sent, waiting, pending = await self._today(settings.telegram_channels[group], now)
        if pending:
            return False  # o scheduler ainda não publicou o anterior
        remaining = stock_target(group) - sent - waiting
        if remaining <= 0:
            return False
        if last is not None and now - last < left / remaining:
            return False
        async with AsyncSession(engine) as session:
            rows = (await session.execute(
                select(StockCandidate)
                .where(StockCandidate.group == group, StockCandidate.status == CANDIDATE,
                       StockCandidate.expires_at > now)
                .order_by(StockCandidate.score.desc(), StockCandidate.id)
                .limit(MAX_TRIES)
            )).scalars().all()
        for row in rows:
            outcome = await self._try(row, group, now)
            if outcome == "ok":
                await _write_time(f"{LAST_POST_PREFIX}{group}", now)
                return True
            if outcome == "retry":
                self._retry_at[group] = now + RETRY_DELAY
                return False
        return False

    async def _try(self, row: StockCandidate, group: str, now: datetime) -> str:
        """"ok" (post criado), "next" (candidata descartada: tenta a próxima) ou "retry" (falha passageira)."""
        offer = offer_from_json(row.offer)
        current, note, transient = await current_offer(self.agent.adapters, offer)
        if current is None:
            if transient:
                return await self._failed(row, note, now)
            await self._close(row.id, "discarded", note, now)
            return "next"
        results = await self.agent._process_for_groups(current, row.category, groups=[group], now=now)
        result = results[0] if results else None
        if result is not None and result.ok:
            self._failures.pop(row.id, None)
            await self._close(row.id, "scheduled", "", now, post_id=result.post_id)
            logger.info(f"📤 Estoque → post {result.post_id} em {group}: {offer.title}")
            return "ok"
        reason = (result.reason if result else None) or self.agent.last_skip_reason or "filtro"
        if result is not None and result.retry:
            return await self._failed(row, reason, now)
        await self._close(row.id, "discarded", reason, now)
        return "next"

    async def _failed(self, row: StockCandidate, reason: str, now: datetime) -> str:
        """Falha passageira: a candidata fica no estoque, até MAX_FAILURES seguidas."""
        self._failures[row.id] += 1
        if self._failures[row.id] >= MAX_FAILURES:
            self._failures.pop(row.id)
            await self._close(row.id, "discarded", f"{MAX_FAILURES} falhas seguidas: {reason}", now)
        minutes = int(RETRY_DELAY.total_seconds() // 60)
        logger.warning(f"📦 Estoque de {row.group}: falha passageira ({reason}); tento de novo em {minutes} min")
        return "retry"

    @staticmethod
    async def _close(row_id: int, status: str, reason: str, now: datetime, post_id: int | None = None) -> None:
        async with AsyncSession(engine) as session:
            await session.execute(
                update(StockCandidate).where(StockCandidate.id == row_id, StockCandidate.status == CANDIDATE)
                .values(status=status, reason=reason[:200], post_id=post_id, updated_at=now)
            )
            await session.commit()

    async def run_loop(self) -> None:
        while True:
            try:
                await self.publish_tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - o laço não pode morrer
                logger.error(f"Estoque: erro na publicação: {type(exc).__name__}: {exc}")
            await asyncio.sleep(settings.stock_tick_seconds)
