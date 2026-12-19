"""Agente de Marketing — Orquestrador principal.

Fluxo:
  1. Descobre ofertas via ``MarketplaceAdapter`` com uma regra de busca de
     config/routing.py (Shopee: keyword no productOfferV2; Mercado Livre:
     categoria no ml_service, só Full; com DISCOVERY_SOURCES=shopee,mercadolivre,
     alterna a cada ciclo), já normalizadas como ``Offer``. Cada oferta vira um
     post por grupo de destino (``target_groups``, refinados pelo título).
  2. Calcula score determinístico a partir de dados reais.
  3. Avalia a regra de promoção real (preço X% abaixo da mediana recente); se
     valer, a mediana vira ``price_ref`` com ``price_ref_type="own_history"``.
  4. Anexa o cupom válido mais específico cadastrado no banco (se houver).
  5. Gera link curto de afiliado pela API oficial; sem link, não posta.
  6. Usa o LLM só para a frase de copy; a legenda final é montada em código.
  7. Agenda o post. Quem publica no Telegram é o SchedulerService.
"""
from __future__ import annotations

import asyncio
import json
import signal
import weakref
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from loguru import logger
from openai import AsyncOpenAI
from sqlalchemy import or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import CATEGORIES as ROUTING_CATEGORIES
from config.routing import (
    GROUPS,
    SEARCH_RULES,
    SearchRule,
    category_for_title,
    group_tag,
    groups_for,
    reclassify,
    resolve_category,
)
from config.settings import LEGACY_KEYS, engine, settings
from core import rotation
from core.admin_bot import AdminBot
from core.coupon_ingest import CouponIngestJob
from core.coupon_job import CouponJob
from core.health import ML_LINK, record_marketplace_result
from core.metrics import MetricsJob
from core.on_demand import OnDemandJob
from core.scheduler import SchedulerService
from core.sent import sent_key
from core.stock import StockJob
from core.watchlist import WatchlistJob
from models.db import ScheduledPost, SentProduct
from models.migrations import run_migrations
from models.offer import Offer
from services.caption import CaptionService, ExpiredCouponError, build_offer_caption
from services.coupons import add_coupon, find_coupon, with_coupon
from services.dedup import find_near_duplicate
from services.marketplaces.base import MarketplaceAdapter, MarketplaceError
from services.marketplaces.manual import SOURCE as SOURCE_ML
from services.marketplaces.manual import ManualEntry, ManualEntryError, ManualMarketplaceAdapter, parse_ml_command
from services.marketplaces.mercadolivre import MercadoLivreAdapter
from services.marketplaces.shopee import ShopeeAdapter
from services.price_history import evaluate, get_observations, local_day, record_observations
from services.scoring import (
    calculate_score,
)
from services.shopee import ShopeeService
from services.sinks.waha_group import WahaGroupSink
from services.sinks.whatsapp_queue import WhatsAppQueueSink
from services.telegram import TelegramService
from services.waha import WahaClient
from services.whatsapp_format import format_offer_line, format_offer_whatsapp

# Espera pelo envio ao WhatsApp em andamento no desligamento. Menor que o
# stop_grace_period do agente no docker-compose.yml.
WAHA_STOP_SECONDS = 40


class ConfigError(RuntimeError):
    """Configuração obrigatória ausente ou inválida."""


def _to_utc(dt: datetime | None) -> datetime | None:
    """O SQLite guarda a hora sem o fuso: tudo vai para o banco em UTC."""
    if dt is None or dt.tzinfo is None:
        return dt
    return dt.astimezone(UTC)


def dedup_key(offer: Offer, group: str | None = None) -> str:
    """Chave de dedup: produto + grupo de destino (sem grupo, a chave antiga)."""
    return sent_key(offer.source, offer.item_id, group)


def _group_or_channel(group: str):
    """Posts do grupo ou do canal dele (os de antes dos grupos guardam o nicho antigo)."""
    channel = settings.telegram_channels.get(group)
    if not channel:
        return ScheduledPost.niche == group
    return or_(ScheduledPost.niche == group, ScheduledPost.channel_id == channel)


@dataclass(frozen=True)
class GroupResult:
    """Resultado de uma oferta num grupo: o post criado ou o motivo de não criar."""
    group: str
    post_id: int | None = None
    reason: str | None = None
    # Falha passageira (link de afiliado ou preparo do post): vale tentar de novo depois.
    retry: bool = False

    @property
    def ok(self) -> bool:
        return self.reason is None


def min_score_for(offer: Offer) -> int:
    """Score mínimo da fonte: ML_MIN_SCORE para o ML quando definido; senão MIN_SCORE."""
    if offer.source == SOURCE_ML and settings.ml_min_score is not None:
        return settings.ml_min_score
    return settings.min_score


# Fontes cuja oferta não informa comissão: o peso da comissão é redistribuído
# entre os outros componentes, senão o score delas teria teto de 90.
SOURCES_WITHOUT_COMMISSION = frozenset({SOURCE_ML})

def score_offer(offer: Offer) -> int:
    if offer.source in SOURCES_WITHOUT_COMMISSION:
        weights = (settings.score_weight_sales, settings.score_weight_rating, settings.score_weight_discount)
        rest = sum(weights)
        if rest > 0:
            factor = (rest + settings.score_weight_commission) / rest
            return calculate_score(
                sales=offer.sales,
                rating=offer.rating,
                discount=offer.discount_pct,
                weight_sales=weights[0] * factor,
                weight_rating=weights[1] * factor,
                weight_discount=weights[2] * factor,
                weight_commission=0,
            )
    return calculate_score(
        sales=offer.sales,
        rating=offer.rating,
        discount=offer.discount_pct,
        commission=offer.commission,
    )


class MarketingAgent:
    """Agente autônomo de marketing de afiliados."""

    def __init__(self):
        missing = [n for n in ("openrouter_api_key", "telegram_bot_token") if not getattr(settings, n)]
        if missing:
            raise ConfigError(f"Obrigatórias no .env: {', '.join(m.upper() for m in missing)}")
        legacy = LEGACY_KEYS.get("TELEGRAM_CHANNELS", []) + LEGACY_KEYS.get("WHATSAPP_GROUPS", [])
        if legacy:
            logger.warning(
                f"Chaves de nicho antigas ignoradas em TELEGRAM_CHANNELS/WHATSAPP_GROUPS: {sorted(set(legacy))}. "
                f"Os destinos agora são os grupos {sorted(GROUPS)} (config/routing.py)."
            )
        for name, mapping in (("TELEGRAM_CHANNELS", settings.telegram_channels),
                              ("WHATSAPP_GROUPS", settings.whatsapp_groups)):
            shared = sorted(g for g, chat in mapping.items() if list(mapping.values()).count(chat) > 1)
            if shared:
                logger.warning(f"{name}: os grupos {shared} usam o mesmo destino; a oferta vai uma vez só por canal")
        orphan = sorted(set(settings.whatsapp_groups) - set(settings.telegram_channels))
        if orphan:
            logger.warning(f"WHATSAPP_GROUPS: {orphan} sem canal no TELEGRAM_CHANNELS não recebem ofertas "
                           "(o item do WhatsApp nasce do post do Telegram)")
        if not settings.telegram_channels:
            hint = (
                " TELEGRAM_CHAT_ID foi substituído por TELEGRAM_CHANNELS."
                if settings.telegram_chat_id
                else ""
            )
            if legacy:
                hint = f" As chaves {sorted(set(legacy))} são nichos antigos: troque pelos grupos."
            raise ConfigError(
                'TELEGRAM_CHANNELS é obrigatório: JSON {"grupo": "chat_id"}, '
                f"grupos válidos: {sorted(GROUPS)}.{hint}"
            )
        self.http_client = httpx.AsyncClient(timeout=40.0, follow_redirects=True)
        openai_client = AsyncOpenAI(
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        # Lança ShopeeAPIError se as credenciais estiverem ausentes.
        self.shopee = ShopeeService()
        self.caption = CaptionService(openai_client, settings.llm_model)
        self.telegram = TelegramService(self.http_client)
        self.waha = self._waha_sink(self.telegram)
        self.whatsapp: WhatsAppQueueSink | None = None
        # Fila assistida só no modo "fila": no modo "waha" a oferta vai direto ao grupo.
        if settings.whatsapp_enabled and self.waha is None:
            if not settings.admin_chat_id:
                raise ConfigError("WHATSAPP_ENABLED=true exige ADMIN_CHAT_ID (chat que recebe os lotes)")
            self.whatsapp = WhatsAppQueueSink(self.telegram)
        if settings.whatsapp_auto.strip().lower() in {"true", "1", "yes", "on"}:
            logger.warning(
                "WHATSAPP_AUTO foi descontinuada e está sendo ignorada: o envio com Baileys foi removido. "
                "Apague-a do .env; para enviar aos grupos, use WHATSAPP_MODE=waha (docs/WHATSAPP.md)."
            )
        self.scheduler = SchedulerService(self.telegram, whatsapp=self.whatsapp)
        self.admin_bot = AdminBot(self.telegram) if settings.admin_chat_id else None
        # Mercado Livre: automático pelo ml_service quando configurado (que também
        # aceita as ofertas do /ml); senão só o /ml manual do admin.
        self.extra_adapters: dict[str, MarketplaceAdapter] = {SOURCE_ML: self._ml_adapter()}
        if self.admin_bot:
            self.admin_bot.register("ml", self._cmd_ml)
        if self.admin_bot and self.waha:
            self.admin_bot.register("wa_off", self.waha.cmd_off)
            self.admin_bot.register("wa_on", self.waha.cmd_on)
            self.admin_bot.register("wa_status", self.waha.cmd_status)
        self.metrics = MetricsJob(self.shopee)

    @staticmethod
    def _waha_sink(telegram: TelegramService) -> WahaGroupSink | None:
        """Envio aos grupos do WhatsApp (só com WHATSAPP_MODE=waha)."""
        if settings.whatsapp_mode != "waha":
            return None
        missing = [n for n in ("waha_url", "waha_api_key", "whatsapp_groups", "admin_chat_id")
                   if not getattr(settings, n)]
        if missing:
            raise ConfigError(f"WHATSAPP_MODE=waha exige no .env: {', '.join(m.upper() for m in missing)}")
        return WahaGroupSink(telegram, WahaClient(settings.waha_url, settings.waha_api_key, settings.waha_session))

    @staticmethod
    def _ml_adapter() -> MarketplaceAdapter:
        if not settings.ml_service_url:
            if SOURCE_ML in settings.discovery_sources:
                raise ConfigError("DISCOVERY_SOURCES com mercadolivre exige ML_SERVICE_URL e ML_SERVICE_TOKEN")
            return ManualMarketplaceAdapter()
        if len(settings.ml_service_token) < 32:
            raise ConfigError("ML_SERVICE_URL exige ML_SERVICE_TOKEN (mínimo 32 caracteres, o mesmo do ml_service)")
        return MercadoLivreAdapter(
            settings.ml_service_url, settings.ml_service_token, cache_hours=settings.ml_link_cache_hours,
        )

    # --- Marketplace ---
    @property
    def marketplace(self) -> MarketplaceAdapter:
        """Adapter ativo. Padrão: Shopee, montado sobre ``self.shopee``."""
        explicit = getattr(self, "_marketplace_explicit", None)
        if explicit is not None:
            return explicit
        # Padrão: acompanha self.shopee (os testes trocam o ShopeeService depois de criar o agente).
        adapter = getattr(self, "_marketplace_default", None)
        if adapter is None or adapter.service is not self.shopee:
            adapter = ShopeeAdapter(self.shopee)
            self._marketplace_default = adapter
        return adapter

    @marketplace.setter
    def marketplace(self, adapter: MarketplaceAdapter) -> None:
        self._marketplace_explicit = adapter

    @property
    def adapters(self) -> dict[str, MarketplaceAdapter]:
        """Todos os marketplaces ativos, por fonte (o principal + extras, ex.: manual)."""
        return {**getattr(self, "extra_adapters", {}), self.marketplace.source: self.marketplace}

    def _next_discovery_adapter(self) -> MarketplaceAdapter:
        """Fonte deste ciclo, em rodízio (contador em memória) sobre DISCOVERY_SOURCES.

        Com o padrão ("shopee") é sempre ``self.marketplace``, como antes.
        """
        sources = settings.discovery_sources
        turn = getattr(self, "_discovery_turn", 0)
        self._discovery_turn = turn + 1
        source = sources[turn % len(sources)]
        if source == "shopee":
            return self.marketplace
        return self.adapters[source]

    # --- Memória de produtos (dedup por item_id + grupo) ---
    async def _check_memory(self, offer: Offer, group: str, now: datetime | None = None) -> str | None:
        """Motivo para NÃO postar agora no grupo (ou None). Dedup temporal, não eterno.

        Tudo vale por grupo: o mesmo produto no grupo_pet não bloqueia o grupo_casa.
        O registro antigo, de antes dos grupos (sem grupo na chave), vale para todos.
        * post do item no grupo em draft/pending/awaiting_approval/sending → bloqueia
          (não duplica rascunho);
        * enviado há menos de REPOST_COOLDOWN_DAYS → bloqueia, EXCETO se houver
          queda real (own_history) E o preço atual estiver pelo menos
          REPOST_MIN_DROP_PCT abaixo do último preço enviado;
        * enviado há mais tempo → elegível de novo.
        Espera ``offer`` já avaliada por ``_apply_price_reference``.
        """
        now = now or datetime.now(UTC)
        async with AsyncSession(engine) as session:
            open_post = (await session.execute(
                select(ScheduledPost.id).where(
                    ScheduledPost.source == offer.source,
                    ScheduledPost.item_id == offer.item_id,
                    # Pelo canal também: pega posts de antes dos grupos (niche = nicho antigo).
                    _group_or_channel(group),
                    ScheduledPost.destination == "telegram",
                    ScheduledPost.status.in_(("draft", "pending", "awaiting_approval", "sending")),
                )
            )).first()
            if open_post:
                return "já há post deste item na fila do grupo"
            rows = (await session.execute(
                select(SentProduct).where(SentProduct.item_id.in_((dedup_key(offer, group), dedup_key(offer))))
            )).scalars().all()
        if not rows:
            return None

        def last_of(row: SentProduct) -> datetime:
            at = row.last_sent_at or row.sent_at
            return at if at.tzinfo else at.replace(tzinfo=UTC)

        sent = max(rows, key=last_of)
        last = last_of(sent)
        if now - last >= timedelta(days=settings.repost_cooldown_days):
            return None
        limit = (sent.last_sent_price or 0) * (1 - settings.repost_min_drop_pct / 100)
        if (
            offer.price_ref_type == "own_history"
            and sent.last_sent_price
            and offer.price_now is not None
            and offer.price_now <= limit
        ):
            logger.info(
                f"🔁 Republicando dentro do cooldown: {offer.title} caiu de R$ {sent.last_sent_price:.2f} "
                f"para R$ {offer.price_now:.2f} (queda real)"
            )
            return None
        return f"enviado há {(now - last).days} dia(s) (cooldown de {settings.repost_cooldown_days})"

    # --- Preço e promoção ---
    async def _apply_price_reference(self, offer: Offer, now: datetime | None = None) -> Offer:
        """Queda real contra o NOSSO histórico → own_history (única fonte do "de")."""
        if offer.price_now is None:
            return offer
        today = local_day(now)
        observations = await get_observations(offer.source, offer.item_id, today=today)
        res = evaluate(float(offer.price_now), observations, today=today)
        if res.is_real:
            return replace(
                offer, price_ref=res.ref, price_ref_type="own_history",
                price_is_lowest=res.is_lowest, price_ref_points=res.n,
                price_ref_days=res.covered_days,
            )
        # Sem queda real, o "preço original" do marketplace nunca vira "de".
        return replace(
            offer, price_is_lowest=res.is_lowest, price_ref_points=res.n, price_ref_days=res.covered_days,
        )

    # --- Canal ---
    @staticmethod
    def _channel_for(niche: str | None) -> str | None:
        """Canal do Telegram do grupo de destino."""
        return settings.telegram_channels.get(niche or "")

    @staticmethod
    def _sub_ids(niche: str | None, post_id: int | str, destination: str = "tg") -> list[str]:
        """sub_ids do link: destino, grupo (sem "grupo_") e post (o post_id fecha a atribuição)."""
        return [destination, group_tag(niche) if niche else "geral", f"p{post_id}"]

    # --- Roteamento (config/routing.py) ---
    @staticmethod
    def target_groups(category: str | None, offer: Offer) -> list[str]:
        """Grupos de destino da oferta (pela categoria e pelo título) que têm canal."""
        return [g for g in groups_for(category, offer.title) if g in settings.telegram_channels]

    @staticmethod
    def active_categories() -> set[str]:
        """Categorias cujos grupos padrão têm canal: as que valem uma busca no ciclo.

        (Uma categoria que só chega a um grupo com canal por refino de título, ex.
        casa → tecnologia para "gamer", descartaria quase tudo o que achasse.)
        """
        have = set(settings.telegram_channels)
        return {k for k, cat in ROUTING_CATEGORIES.items() if set(cat.groups) & have}

    def _pick_rule(self, source: str) -> SearchRule | None:
        """Regra de busca deste ciclo, em rodízio (core/rotation.py).

        Entre as categorias ativas, a que está há mais tempo sem busca nesta fonte
        (o último uso da categoria é o da sua busca mais recente; nunca buscada vem
        antes); dentro dela, a busca usada há mais tempo. Empate: sorteio. O uso é
        marcado na memória na hora; ``run`` o grava no banco.
        """
        active = self.active_categories()
        rules = [r for r in SEARCH_RULES if r.source == source and r.category in active]
        used = self.__dict__.setdefault("_last_used", {}).setdefault(source, {})
        rule = rotation.choose(rules, used)
        if rule is None:
            return None
        self.__dict__["_picked_last"] = used.get(rule.query)
        used[rule.query] = self.__dict__.get("_pick_now") or datetime.now(UTC)
        return rule

    async def _process_for_groups(
        self, offer: Offer, category: str | None, seen: dict[str, list[tuple[str, str, str]]] | None = None,
        groups: list[str] | None = None, *, dry_run: bool = False, now: datetime | None = None,
        curated: bool = False, require_approval: bool | None = None, near_duplicate: bool = True,
    ) -> list[GroupResult]:
        """Um post por grupo de destino, cada um com dedup, cooldown e quase-duplicado próprios.

        ``seen`` guarda, por grupo, os títulos recentes (para o quase-duplicado
        entre ofertas do mesmo ciclo); ``groups`` fixa os grupos (ex.: /ml num grupo).
        ``near_duplicate=False`` dispensa o filtro de título parecido (/ml e
        relâmpago, como antes dos grupos). Dois grupos no mesmo canal recebem um
        post só (o do primeiro grupo).
        """
        seen = {} if seen is None else seen
        targets = self.target_groups(category, offer) if groups is None else groups
        if not targets:
            self._skip(f"sem grupo de destino com canal (categoria {category or 'n/d'})", offer)
            return []
        results: list[GroupResult] = []
        channels: set[str] = set()
        for group in targets:
            channel = self._channel_for(group)
            if channel in channels:
                logger.info(f"{group} usa o mesmo canal de outro grupo desta oferta; um post só: {offer.title}")
                continue
            channels.add(channel)
            if group not in seen:
                seen[group] = await self._recent_titles(group, now)
            # Só compara com OUTROS itens: o próprio item é decidido pelo cooldown
            # (que permite republicar com queda real).
            others = [t for src, item, t in seen[group] if (src, item) != (offer.source, offer.item_id)]
            dup = near_duplicate and find_near_duplicate(offer.title, others, settings.near_duplicate_threshold)
            if dup:
                reason = f"quase duplicado ({dup[1]:.2f}) de '{dup[0][:60]}' em {group}"
                self._skip(reason, offer)
                results.append(GroupResult(group, reason=reason))
                continue
            try:
                async with self._offer_lock():
                    ok = await self._process_offer_unlocked(
                        offer, group, dry_run=dry_run, now=now, curated=curated, require_approval=require_approval,
                    )
                    result = GroupResult(
                        group, post_id=self.last_post_id, reason=None if ok else (self.last_skip_reason or "filtro"),
                        retry=not ok and getattr(self, "last_skip_retry", False),
                    )
            except Exception as exc:  # noqa: BLE001 - um grupo não derruba os outros
                logger.error(f"Erro ao processar {offer.title} para {group}: {type(exc).__name__}: {exc}")
                result = GroupResult(group, reason=f"erro ao preparar o post ({type(exc).__name__})", retry=True)
            results.append(result)
            if result.ok:
                seen[group].append((offer.source, offer.item_id, offer.title))
        return results

    # --- Link de afiliado (API oficial, nunca URL crua) ---
    async def _resolve_affiliate_link(self, offer: Offer, sub_ids: list[str]) -> str:
        """Link curto gerado pela API oficial do marketplace, ou ''."""
        if not offer.link_product:
            return ""
        adapter = self.adapters.get(offer.source, self.marketplace)
        # Só conta para o alerta de saúde quando o ml_service é chamado de fato:
        # link do /ml ou do cache não prova que a sessão do Chrome está viva.
        via_service = isinstance(adapter, MercadoLivreAdapter) and adapter.needs_service(offer)
        try:
            link = await adapter.make_affiliate_link(offer, sub_ids) or ""
        except MarketplaceError as exc:
            logger.error(f"{offer.source} recusou o link de {offer.title}: {exc}")
            if via_service:
                # Sessão expirada aparece aqui (a busca funciona sem login): vai para o alerta.
                await record_marketplace_result(ML_LINK, ok=False, error=str(exc), code=exc.code)
            return ""
        if via_service:
            await record_marketplace_result(ML_LINK, ok=True)
        return link

    # --- Agendamento ---
    async def _create_draft(
        self, offer: Offer, niche: str, channel_id: str, destination: str = "telegram",
        now: datetime | None = None,
    ) -> int:
        """Cria o post em ``draft`` para obter o id usado no sub_id."""
        when = now or datetime.now(UTC)
        async with AsyncSession(engine) as session:
            post = ScheduledPost(
                destination=destination,
                product_name=offer.title,
                item_id=offer.item_id,
                shop_id=offer.shop_id,
                niche=niche,
                channel_id=channel_id,
                price=offer.price_now,
                image_url=offer.image or "",
                scheduled_time=when,
                created_at=when,
                status="draft",
                source=offer.source,
                coupon_code=offer.coupon_code,
                coupon_valid_until=_to_utc(offer.coupon_valid_until),
                deal_kind=offer.deal_kind,
                deal_ends_at=_to_utc(offer.deal_ends_at),
                score=score_offer(offer),
            )
            session.add(post)
            await session.commit()
            await session.refresh(post)
            return int(post.id)

    async def _finish_post(
        self,
        post_id: int,
        offer: Offer,
        niche: str,
        *,
        status: str,
        sub_ids: list[str],
        caption: str = "",
        affiliate_link: str = "",
        now: datetime | None = None,
    ) -> None:
        """Fecha o draft: ``pending``/``awaiting_approval``, ``link_refused``, ``expired`` ou ``failed``."""
        when = now or datetime.now(UTC)
        async with AsyncSession(engine) as session:
            post = await session.get(ScheduledPost, post_id)
            post.status = status
            post.sub_ids = json.dumps(sub_ids)
            post.caption = caption
            post.affiliate_link = affiliate_link
            post.scheduled_time = when
            # O cooldown (sent_product) só é gravado quando o post sai (core/sent.py).
            await session.commit()

    # --- Processamento de uma única oferta ---
    def _skip(self, reason: str, offer: Offer, retry: bool = False) -> bool:
        """Registra o motivo de não agendar (lido pelo bot do admin no /ml) e retorna False.

        ``retry``: falha passageira, não da oferta (o estoque guarda a candidata e tenta depois).
        """
        self.last_skip_reason, self.last_skip_retry = reason, retry
        logger.info(f"[SKIP] {reason}: {offer.title}")
        return False

    def _offer_lock(self) -> asyncio.Lock:
        """Lock do processamento de oferta, um por event loop (os testes usam vários)."""
        locks = getattr(self, "_offer_locks", None)
        if locks is None:
            # Chave fraca: loop encerrado sai do dicionário (sem reaproveitar lock velho).
            locks = self._offer_locks = weakref.WeakKeyDictionary()
        loop = asyncio.get_running_loop()
        if loop not in locks:
            locks[loop] = asyncio.Lock()
        return locks[loop]

    async def _process_offer(
        self, offer: Offer, niche: str, dry_run: bool = False, now: datetime | None = None,
        curated: bool = False, require_approval: bool | None = None,
    ) -> bool:
        """Processa uma oferta, uma de cada vez (ver ``_process_offer_unlocked``).

        Ciclo, relâmpago, watchlist, /ml e CouponJob rodam em tarefas paralelas e
        leem ``last_skip_reason``/``last_post_id`` logo depois desta chamada, sem
        ``await`` no meio. Com o lock, nenhuma outra tarefa sobrescreve esses
        campos entre o fim do processamento e a leitura.
        """
        async with self._offer_lock():
            return await self._process_offer_unlocked(
                offer, niche, dry_run=dry_run, now=now, curated=curated, require_approval=require_approval,
            )

    async def _process_offer_unlocked(
        self, offer: Offer, niche: str, dry_run: bool = False, now: datetime | None = None,
        curated: bool = False, require_approval: bool | None = None,
    ) -> bool:
        """Processa uma oferta. Retorna True se ela foi (ou seria) agendada.

        ``curated=True`` dispensa só o score, que depende de vendas/nota/comissão:
        oferta escolhida pelo admin (/ml) ou já filtrada pelo critério próprio
        dos posts com cupom (CouponJob: desconto efetivo e nota).
        Histórico de preço, cooldown, canal, cupom e aprovação valem igual.
        ``require_approval`` sobrepõe REQUIRE_APPROVAL (ex.: COUPON_REQUIRE_APPROVAL).
        Oferta que já chega com cupom (CouponJob) mantém o cupom dela.
        """
        now = now or datetime.now(UTC)
        self.last_skip_reason, self.last_post_id, self.last_skip_retry = None, None, False
        if offer.deal_kind == "flash":
            remaining = offer.deal_ends_at - now
            if remaining < timedelta(minutes=settings.flash_min_remaining_minutes):
                return self._skip(f"⚡ relâmpago acaba em {remaining}", offer)

        # Referência de preço ANTES do dedup: a queda real libera republicação no cooldown.
        offer = await self._apply_price_reference(offer, now)
        blocked = await self._check_memory(offer, niche, now)
        if blocked:
            return self._skip(f"🚫 {blocked} ({offer.item_id})", offer)

        score = score_offer(offer)
        min_score = min_score_for(offer)
        if not curated and score < min_score:
            return self._skip(f"📉 score {score} < {min_score}", offer)

        if not offer.image:
            return self._skip("🖼️ sem imagem", offer)

        if not offer.link_product:
            return self._skip("sem link do produto para gerar link de afiliado", offer)

        channel_id = self._channel_for(niche)
        if not channel_id:
            return self._skip(f"grupo '{niche}' sem canal configurado", offer)

        if not offer.coupon_code:
            offer = with_coupon(offer, await find_coupon(offer, niche))
        promo = offer.price_ref_type == "own_history"

        if dry_run:
            sub_ids = self._sub_ids(niche, "dryrun")
            link = await self._resolve_affiliate_link(offer, sub_ids)
            if not link:
                return False
            copy = await self.caption.generate(offer)
            caption = build_offer_caption(offer, copy, link)
            logger.info(
                f"[DRY-RUN] Postaria em {channel_id} (grupo {niche}): {offer.title} | "
                f"score {score} | promoção={promo} | sub_ids={sub_ids}\n{caption}"
            )
            wa_channel = self._whatsapp_channel(niche)
            if wa_channel:
                wa_text = format_offer_whatsapp(offer, copy, link)
                logger.info(f"[DRY-RUN] WhatsApp ({wa_channel}), texto do item:\n{wa_text}")
            return True

        post_id = await self._create_draft(offer, niche, channel_id, now=now)
        sub_ids = self._sub_ids(niche, post_id)
        try:
            link = await self._resolve_affiliate_link(offer, sub_ids)
            if not link:
                await self._finish_post(post_id, offer, niche, status="link_refused", sub_ids=sub_ids, now=now)
                return self._skip("o marketplace recusou o link de afiliado", offer, retry=True)

            copy = await self.caption.generate(offer, tone="entusiasmado")
            try:
                caption = build_offer_caption(offer, copy, link)
            except ExpiredCouponError as exc:
                await self._finish_post(post_id, offer, niche, status="expired", sub_ids=sub_ids, now=now)
                return self._skip(f"post {post_id} não agendado: {exc}", offer)
            approval = settings.require_approval if require_approval is None else require_approval
            status = "awaiting_approval" if approval else "pending"
            await self._finish_post(
                post_id, offer, niche, status=status, sub_ids=sub_ids, caption=caption,
                affiliate_link=link, now=now,
            )
        except Exception as exc:  # noqa: BLE001
            # Rascunho nunca fica órfão: um draft parado bloquearia o item para sempre.
            await self._finish_post(post_id, offer, niche, status="failed", sub_ids=sub_ids, now=now)
            logger.error(f"Post {post_id} ({offer.title}) falhou antes de agendar: {type(exc).__name__}: {exc}")
            return self._skip(f"erro ao preparar o post {post_id}", offer, retry=True)
        self.last_post_id = post_id
        logger.info(f"📅 Post {post_id} agendado: {offer.title} → {channel_id}")
        await self._queue_whatsapp(
            offer, niche, copy, parent_post_id=post_id, held=status == "awaiting_approval", batchable=not curated,
        )
        return True

    def _whatsapp_channel(self, niche: str) -> str | None:
        """Destino da oferta no WhatsApp: grupo (modo waha), "wa:<grupo>" (fila) ou None."""
        if settings.whatsapp_mode == "waha":
            return settings.whatsapp_groups.get(niche)
        return f"wa:{niche}" if getattr(self, "whatsapp", None) is not None else None

    async def _queue_whatsapp(
        self, offer: Offer, niche: str, copy: str, parent_post_id: int | None = None, held: bool = False,
        batchable: bool = True,
    ) -> int | None:
        """Item do WhatsApp (grupo ou fila assistida): link curto PRÓPRIO (sub_ids "wa").

        Com ``held=True`` (post do Telegram aguardando aprovação) o item fica em
        ``wa_held`` e só entra na fila quando o post for aprovado (approve_post);
        rejeição ou expiração do post cancelam o item junto.

        No modo waha, só o item que pode ir em lote ganha a linha do lote
        (``wa_line``). /ml e cupons (``batchable=False``) e relâmpago saem
        sozinhos, com foto, sem esperar o lote, como antes do lote existir.
        """
        channel_id = self._whatsapp_channel(niche)
        if channel_id is None:
            logger.debug(f"Grupo '{niche}' sem destino no WhatsApp: {offer.title}")
            return None
        if await self._whatsapp_open(offer, channel_id):
            # Dois grupos de destino com o mesmo grupo do WhatsApp: a oferta vai uma vez só.
            logger.info(f"Oferta já na fila de {channel_id} no WhatsApp: {offer.title}")
            return None
        post_id = await self._create_draft(offer, niche, channel_id, destination="whatsapp")
        sub_ids = self._sub_ids(niche, post_id, destination="wa")
        link = await self._resolve_affiliate_link(offer, sub_ids)
        async with AsyncSession(engine) as session:
            post = await session.get(ScheduledPost, post_id)
            post.sub_ids = json.dumps(sub_ids)
            post.parent_post_id = parent_post_id
            if not link:
                post.status = "link_refused"
            else:
                try:
                    post.caption = format_offer_whatsapp(offer, copy, link)
                    post.affiliate_link = link
                    if settings.whatsapp_mode == "waha" and batchable and offer.deal_kind != "flash":
                        post.wa_line = format_offer_line(offer, link)
                except ExpiredCouponError:
                    post.status = "expired"
            await session.commit()
            await session.refresh(post)
            session.expunge(post)
        if post.status != "draft":
            return None
        if held:
            async with AsyncSession(engine) as session:
                held_post = await session.get(ScheduledPost, post_id)
                held_post.status = "wa_held"
                await session.commit()
            logger.info(f"⏸️ Oferta {post_id} do WhatsApp aguardando a aprovação do post {parent_post_id}")
            return post_id
        if settings.whatsapp_mode == "waha":
            async with AsyncSession(engine) as session:
                group_post = await session.get(ScheduledPost, post_id)
                group_post.status = "pending"
                await session.commit()
        else:
            await self.whatsapp.send(post)
        logger.info(f"🟢 Oferta {post_id} na fila do WhatsApp ({niche})")
        return post_id

    @staticmethod
    async def _whatsapp_open(offer: Offer, channel_id: str) -> bool:
        """Item do mesmo produto ainda a sair no mesmo destino do WhatsApp."""
        async with AsyncSession(engine) as session:
            return (await session.execute(
                select(ScheduledPost.id).where(
                    ScheduledPost.destination == "whatsapp",
                    ScheduledPost.channel_id == channel_id,
                    ScheduledPost.source == offer.source,
                    ScheduledPost.item_id == offer.item_id,
                    ScheduledPost.status.in_(("draft", "wa_held", "wa_queued", "pending", "sending")),
                )
            )).first() is not None

    @staticmethod
    async def _recent_titles(niche: str, now: datetime | None = None) -> list[tuple[str, str, str]]:
        """(fonte, item, título) agendados/publicados no grupo nos últimos NEAR_DUPLICATE_DAYS dias.

        Pelo canal também: inclui os posts de antes dos grupos no mesmo canal.
        """
        since = (now or datetime.now(UTC)) - timedelta(days=settings.near_duplicate_days)
        async with AsyncSession(engine) as session:
            rows = (await session.execute(
                select(ScheduledPost.source, ScheduledPost.item_id, ScheduledPost.product_name).where(
                    _group_or_channel(niche),
                    ScheduledPost.destination == "telegram",
                    ScheduledPost.status.in_(("pending", "awaiting_approval", "sending", "published")),
                    ScheduledPost.created_at >= since,
                )
            )).all()
        return [(src, item or "", title) for src, item, title in rows]

    # --- Ciclo principal ---
    @staticmethod
    def _min_discount(offers: list[Offer], source: str) -> list[Offer]:
        """Shopee: só ofertas com desconto de pelo menos SHOPEE_MIN_DISCOUNT_PCT.

        Aplicado DEPOIS de gravar o histórico de preço: todo resultado vira observação.
        """
        minimum = settings.shopee_min_discount_pct
        if source != "shopee" or minimum <= 0:
            return offers
        kept = [o for o in offers if (o.discount_pct or 0) >= minimum]
        if len(kept) < len(offers):
            logger.info(f"Shopee: {len(offers) - len(kept)} oferta(s) com desconto abaixo de {minimum:g}% ignoradas")
        return kept

    @staticmethod
    async def _search(adapter: MarketplaceAdapter, rule: SearchRule) -> list[Offer]:
        if rule.source == "mercadolivre":
            return await adapter.search_category(rule.query)
        return await adapter.search_offers(rule.query)

    @property
    def stock(self) -> StockJob:
        """Estoque por grupo (core/stock.py), um por agente."""
        job = self.__dict__.get("_stock")
        if job is None:
            job = self.__dict__["_stock"] = StockJob(self)
        return job

    async def run_cycle(self, dry_run: bool = False, now: datetime | None = None) -> int:
        """Ciclo de busca: enche o estoque (CICLO_MODO=estoque) ou publica direto (direto)."""
        if settings.ciclo_modo == "estoque":
            return await self.stock.run_cycle(dry_run=dry_run, now=now)
        return await self.run(dry_run=dry_run, now=now)

    @staticmethod
    def _warn_unreachable_target() -> None:
        """Avisa quando os limites do Telegram não deixam bater a meta do estoque."""
        if settings.ciclo_modo != "estoque":
            return
        start, end = settings.posting_hours_start, settings.posting_hours_end
        hours = 24 if start == end else (end - start) % 24 or 24  # 0–24 também é o dia todo
        by_interval = hours * 60 // max(settings.min_minutes_between_posts, 1)
        target = settings.telegram_target_per_group_per_day
        reachable = min(target, settings.max_posts_per_channel_per_day, by_interval)
        if reachable < target:
            logger.warning(
                f"📦 Meta de {target} posts por grupo por dia inalcançável: no máximo {reachable} "
                f"(MAX_POSTS_PER_CHANNEL_PER_DAY={settings.max_posts_per_channel_per_day}, "
                f"MIN_MINUTES_BETWEEN_POSTS={settings.min_minutes_between_posts} em {hours} h de janela)"
            )

    async def run(self, dry_run: bool = False, now: datetime | None = None) -> int:
        """Ciclo direto: uma busca → score → promoção → cupom → link → copy → agenda (por grupo)."""
        adapter = self._next_discovery_adapter()
        now = now or datetime.now(UTC)
        self._last_used = getattr(self, "_last_used", {})
        self._last_used[adapter.source] = await rotation.load(adapter.source, now)
        self._pick_now, self._picked_last = now, None
        rule = self._pick_rule(adapter.source)
        if rule is None:
            logger.warning(f"Nenhuma regra de busca de {adapter.source} tem grupo de destino com canal")
            return 0
        previous = self._picked_last
        when = previous.astimezone(ZoneInfo(settings.timezone)).strftime("%d/%m %H:%M") if previous else "nunca"
        logger.info(f"🔁 Rodízio: {rule.category} / {rule.query} (última vez: {when})")
        if not dry_run:
            # Antes da busca: uma busca que falha também passa a vez.
            await rotation.mark(adapter.source, rule.query, now)
        logger.info(f"🎲 Categoria: {rule.category} | busca: {rule.query} ({adapter.source}) → {rule.target_groups}")
        try:
            offers = await self._search(adapter, rule)
        except MarketplaceError as exc:
            logger.error(f"Falha ao buscar ofertas ({adapter.source}): {exc}")
            await record_marketplace_result(adapter.source, ok=False, error=str(exc), code=exc.code)
            return 0
        await record_marketplace_result(adapter.source, ok=True)
        if not dry_run:
            # Todo resultado vira observação de preço ANTES de qualquer filtro.
            await record_observations(offers, niche=rule.category, now=now)

        logger.info(f"🔎 {len(offers)} produtos encontrados em '{rule.query}' ({adapter.source})")
        offers = self._min_discount(offers, adapter.source)

        # Melhores primeiro; para ao atingir o máximo de produtos por ciclo e
        # pula quase duplicados (o mesmo produto costuma vir de lojas diferentes
        # com títulos parecidos), no ciclo e entre os posts recentes de cada grupo.
        offers.sort(key=score_offer, reverse=True)
        scheduled = 0
        seen: dict[str, list[tuple[str, str, str]]] = {}
        for offer in offers:
            if scheduled >= settings.max_posts_per_cycle:
                break
            category = reclassify(rule.category, offer.title, settings.telegram_channels)
            if category != rule.category:
                logger.info(f"🔀 Categoria pelo título: {rule.category} -> {category}: {offer.title}")
            results = await self._process_for_groups(offer, category, seen, dry_run=dry_run, now=now)
            if any(r.ok for r in results):
                scheduled += 1

        verb = "simulado(s)" if dry_run else "agendado(s)"
        logger.info(f"✅ Ciclo concluído: {scheduled} produto(s) {verb}.")
        return scheduled

    # --- Mercado Livre manual (/ml) ---
    async def add_manual_offer(self, entry: ManualEntry, now: datetime | None = None) -> str:
        """Oferta manual pelo MESMO fluxo: histórico de preço, cooldown, fila e aprovação.

        ``entry.niche`` é um grupo (só ele) ou uma categoria (os grupos dela, pelo título).
        """
        now = now or datetime.now(UTC)
        offer = entry.offer
        category = resolve_category(entry.niche)
        groups = None if category else [entry.niche]
        await record_observations([offer], niche=category or category_for_title(offer.title), now=now)
        if entry.coupon_code:
            # Veio do admin autenticado: entra ativo, preso a este item (vale em todos os grupos), com validade.
            await add_coupon(
                entry.coupon_code, entry.coupon_valid_until, source=offer.source,
                item_id=offer.item_id, niche=None, now=now, status="active",
            )
        warnings: list[str] = []
        if entry.id_from_hash:
            warnings.append(
                "⚠️ Sem código MLB: o histórico de preço deste produto fica preso a este link. "
                "Informe 'mlb MLB...' ou a URL do anúncio para acumular histórico."
            )
            similar = await self._similar_manual_post(offer, now)
            if similar is not None:
                warnings.append(
                    f"⚠️ Este título parece o mesmo produto do post #{similar}; "
                    "use 'mlb MLB...' para unificar o histórico."
                )
        self.last_skip_reason = None
        # Título parecido não bloqueia o /ml: o aviso acima basta (o admin escolheu a oferta).
        results = await self._process_for_groups(
            offer, category, groups=groups, now=now, curated=True, near_duplicate=False,
        )
        status = "aguardando aprovação" if settings.require_approval else "na fila de publicação"
        lines = [f"• {r.group}: post #{r.post_id}" if r.ok else f"• {r.group}: não agendei ({r.reason})"
                 for r in results]
        if any(r.ok for r in results):
            head = f"✅ Oferta do Mercado Livre agendada ({status}):"
        elif results:
            head = "Não agendei em nenhum grupo:"
        else:
            head = f"Não agendei: {self.last_skip_reason or 'filtro do agente'}."
        return "\n".join([head, *lines, *warnings])

    @staticmethod
    async def _similar_manual_post(offer: Offer, now: datetime) -> int | None:
        """Post recente do ML com título parecido e OUTRO id (provável mesmo produto)."""
        since = now - timedelta(days=settings.near_duplicate_days)
        async with AsyncSession(engine) as session:
            rows = (await session.execute(
                select(ScheduledPost.id, ScheduledPost.item_id, ScheduledPost.product_name).where(
                    ScheduledPost.source == offer.source,
                    ScheduledPost.destination == "telegram",
                    ScheduledPost.created_at >= since,
                    ScheduledPost.status.in_(("pending", "awaiting_approval", "sending", "published")),
                )
            )).all()
        by_title = {title: post_id for post_id, item_id, title in rows if item_id != offer.item_id}
        dup = find_near_duplicate(offer.title, list(by_title), settings.near_duplicate_threshold)
        return by_title[dup[0]] if dup else None

    async def _cmd_ml(self, arg: str) -> str:
        photo = getattr(self.admin_bot, "current_photo", None) if getattr(self, "admin_bot", None) else None
        try:
            entry = parse_ml_command(arg, photo_file_id=photo)
        except ManualEntryError as exc:
            return f"❌ {exc}"
        return await self.add_manual_offer(entry)

    # --- Pista relâmpago ---
    @classmethod
    def niche_for(cls, offer: Offer) -> str | None:
        """Categoria (com grupo de destino com canal) cujas keywords mais aparecem no título.

        Para ofertas que chegam sem categoria (relâmpago, watchlist antiga, cupom do ML).
        """
        return category_for_title(offer.title, settings.telegram_channels)

    async def run_flash(self, dry_run: bool = False, now: datetime | None = None) -> int:
        """Busca ofertas relâmpago no marketplace (se ele identificar) e agenda as válidas."""
        adapter = self.marketplace
        if not adapter.supports_flash:
            return 0
        try:
            offers = await adapter.search_flash_offers()
        except MarketplaceError as exc:
            logger.error(f"Falha ao buscar relâmpago ({adapter.source}): {exc}")
            await record_marketplace_result(adapter.source, ok=False, error=f"relâmpago: {exc}")
            return 0
        if not dry_run:
            # Relâmpago também alimenta o histórico de preço (como o ciclo normal).
            niches = {(o.source, o.item_id): self.niche_for(o) for o in offers}
            await record_observations(offers, now=now, niches=niches)
        scheduled = 0
        for offer in offers:
            if offer.deal_kind != "flash":
                logger.warning(f"{adapter.source} devolveu oferta não relâmpago na busca relâmpago: {offer.title}")
                continue
            category = self.niche_for(offer)
            if category is None:
                logger.info(f"⚡ [SKIP] Relâmpago sem categoria com grupo de destino: {offer.title}")
                continue
            results = await self._process_for_groups(offer, category, dry_run=dry_run, now=now, near_duplicate=False)
            if any(r.ok for r in results):
                scheduled += 1
        return scheduled

    async def flash_loop(self) -> None:
        if not self.marketplace.supports_flash:
            logger.info(f"⚡ {self.marketplace.source}: API não identifica ofertas relâmpago; pista relâmpago ociosa")
            return
        while True:
            try:
                await self.run_flash()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Erro na pista relâmpago: {exc}")
            await asyncio.sleep(settings.flash_poll_minutes * 60)

    # --- Cupons do canal oficial do ML ---
    async def notify_admin(self, text: str) -> None:
        """Mensagem ao chat do admin (sem ADMIN_CHAT_ID: só log)."""
        if not settings.admin_chat_id:
            logger.warning(f"Sem ADMIN_CHAT_ID para avisar: {text[:120]}")
            return
        await self.telegram.send_message(settings.admin_chat_id, text)

    def coupon_ingest_job(self) -> CouponIngestJob:
        return CouponIngestJob(notify=self.notify_admin, after_run=CouponJob(self).run)

    # --- Loop do agente ---
    @staticmethod
    def _stop_on_sigterm() -> None:
        """``docker stop`` (SIGTERM) encerra como o Ctrl+C, passando pelo ``finally`` do ``start``."""
        try:
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
        except (NotImplementedError, RuntimeError):
            pass  # Windows, ou fora da thread principal (testes)

    async def _stop_waha(self, task: asyncio.Task) -> None:
        """Para o laço do WhatsApp sem deixar post em ``sending``: o envio em andamento termina."""
        self.waha.request_stop()
        _, unfinished = await asyncio.wait({task}, timeout=WAHA_STOP_SECONDS)
        if unfinished:
            logger.warning("WhatsApp: o envio não terminou a tempo; o post vira 'unknown' na próxima subida")
            task.cancel()

    async def start(self, dry_run: bool = False):
        """Aplica migrações e roda o ciclo + scheduler em background."""
        async with engine.begin() as conn:
            await conn.run_sync(run_migrations)

        logger.info(
            f"🚀 AGENTE DE MARKETING DE AFILIADOS — ATIVO | grupos com canal: "
            f"{sorted(settings.telegram_channels)}"
        )

        if dry_run:
            try:
                await self.run_cycle(dry_run=True)
            finally:
                await self.aclose()
            logger.info("✅ Dry-run concluído.")
            return

        self._stop_on_sigterm()
        self.scheduler.write_heartbeat()
        scheduler_task = asyncio.create_task(self.scheduler.run_loop())
        metrics_task = asyncio.create_task(self.metrics.run_loop())
        flash_task = asyncio.create_task(self.flash_loop())
        watchlist_task = asyncio.create_task(WatchlistJob(self).run_loop())
        admin_task = asyncio.create_task(self.admin_bot.run_loop()) if self.admin_bot else None
        coupon_task = asyncio.create_task(self.coupon_ingest_job().run_loop()) if settings.coupons_enabled else None
        waha_task = asyncio.create_task(self.waha.run_loop()) if self.waha else None
        on_demand_task = asyncio.create_task(OnDemandJob(self).run_loop())
        self._warn_unreachable_target()
        stock_task = asyncio.create_task(self.stock.run_loop()) if settings.ciclo_modo == "estoque" else None
        try:
            while True:
                try:
                    await self.run_cycle()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.error(f"Erro no ciclo principal: {exc}")
                    await asyncio.sleep(60)
                    continue
                logger.info(f"💤 Dormindo {settings.cycle_interval_hours}h...")
                await asyncio.sleep(settings.cycle_interval_hours * 3600)
        except asyncio.CancelledError:
            logger.info("Agente encerrado pelo usuário.")
        finally:
            scheduler_task.cancel()
            metrics_task.cancel()
            flash_task.cancel()
            watchlist_task.cancel()
            on_demand_task.cancel()
            if stock_task:
                stock_task.cancel()
            if admin_task:
                admin_task.cancel()
            if coupon_task:
                coupon_task.cancel()
            try:
                if waha_task:
                    await self._stop_waha(waha_task)
            finally:
                await self.aclose()
            logger.info("🔒 Recursos liberados. Agente finalizado.")

    async def aclose(self) -> None:
        await self.http_client.aclose()
        await self.shopee.aclose()
        for adapter in getattr(self, "extra_adapters", {}).values():
            await adapter.aclose()
        if getattr(self, "waha", None) is not None:
            await self.waha.client.aclose()
