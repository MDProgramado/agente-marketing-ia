"""Agente de Marketing — Orquestrador principal.

Fluxo:
  1. Descobre ofertas via ``MarketplaceAdapter`` (Shopee, productOfferV2 por
     keyword do nicho; com DISCOVERY_SOURCES=shopee,mercadolivre, alterna a
     cada ciclo com o ml_service), já normalizadas como ``Offer``.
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
import random
import signal
import weakref
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
from loguru import logger
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.niches import NICHES
from config.settings import engine, settings
from core.admin_bot import AdminBot
from core.coupon_ingest import CouponIngestJob
from core.coupon_job import CouponJob
from core.health import ML_LINK, record_marketplace_result
from core.metrics import MetricsJob
from core.scheduler import SchedulerService
from core.sent import sent_key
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
from services.whatsapp_format import format_offer_whatsapp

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


def dedup_key(offer: Offer) -> str:
    """Chave de dedup/histórico. Shopee mantém o itemId puro (compatível com o banco)."""
    return sent_key(offer.source, offer.item_id)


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
        if not settings.telegram_channels:
            hint = (
                " TELEGRAM_CHAT_ID foi substituído por TELEGRAM_CHANNELS."
                if settings.telegram_chat_id
                else ""
            )
            raise ConfigError(
                'TELEGRAM_CHANNELS é obrigatório: JSON {"nicho": "chat_id"}, '
                f"nichos válidos: {sorted(NICHES)}.{hint}"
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

    # --- Memória de produtos (dedup por item_id) ---
    async def _check_memory(self, offer: Offer, now: datetime | None = None) -> str | None:
        """Motivo para NÃO postar agora (ou None). Dedup temporal, não eterno.

        * post do item em draft/pending/awaiting_approval/sending → bloqueia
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
                    ScheduledPost.destination == "telegram",
                    ScheduledPost.status.in_(("draft", "pending", "awaiting_approval", "sending")),
                )
            )).first()
            if open_post:
                return "já há post deste item na fila"
            sent = (await session.execute(
                select(SentProduct).where(SentProduct.item_id == dedup_key(offer))
            )).scalars().first()
        if sent is None:
            return None
        last = sent.last_sent_at or sent.sent_at
        last = last if last.tzinfo else last.replace(tzinfo=UTC)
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
        """Canal do nicho; um produto só vai para o canal do seu nicho."""
        return settings.telegram_channels.get(niche or "")

    @staticmethod
    def _sub_ids(niche: str | None, post_id: int | str, destination: str = "tg") -> list[str]:
        """sub_ids do link: destino, nicho e post (o post_id fecha a atribuição)."""
        return [destination, niche or "geral", f"p{post_id}"]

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
    def _skip(self, reason: str, offer: Offer) -> bool:
        """Registra o motivo de não agendar (lido pelo bot do admin no /ml) e retorna False."""
        self.last_skip_reason = reason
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
        self.last_skip_reason, self.last_post_id = None, None
        if offer.deal_kind == "flash":
            remaining = offer.deal_ends_at - now
            if remaining < timedelta(minutes=settings.flash_min_remaining_minutes):
                return self._skip(f"⚡ relâmpago acaba em {remaining}", offer)

        # Referência de preço ANTES do dedup: a queda real libera republicação no cooldown.
        offer = await self._apply_price_reference(offer, now)
        blocked = await self._check_memory(offer, now)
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
            return self._skip(f"nicho '{niche}' sem canal configurado", offer)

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
                f"[DRY-RUN] Postaria em {channel_id} (nicho {niche}): {offer.title} | "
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
                return self._skip("o marketplace recusou o link de afiliado", offer)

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
            return self._skip(f"erro ao preparar o post {post_id}", offer)
        self.last_post_id = post_id
        logger.info(f"📅 Post {post_id} agendado: {offer.title} → {channel_id}")
        await self._queue_whatsapp(offer, niche, copy, parent_post_id=post_id, held=status == "awaiting_approval")
        return True

    def _whatsapp_channel(self, niche: str) -> str | None:
        """Destino da oferta no WhatsApp: grupo do nicho (modo waha), "wa:<nicho>" (fila) ou None."""
        if settings.whatsapp_mode == "waha":
            return settings.whatsapp_groups.get(niche)
        return f"wa:{niche}" if getattr(self, "whatsapp", None) is not None else None

    async def _queue_whatsapp(
        self, offer: Offer, niche: str, copy: str, parent_post_id: int | None = None, held: bool = False
    ) -> int | None:
        """Item do WhatsApp (grupo do nicho ou fila assistida): link curto PRÓPRIO (sub_ids "wa").

        Com ``held=True`` (post do Telegram aguardando aprovação) o item fica em
        ``wa_held`` e só entra na fila quando o post for aprovado (approve_post);
        rejeição ou expiração do post cancelam o item junto.
        """
        channel_id = self._whatsapp_channel(niche)
        if channel_id is None:
            logger.debug(f"Nicho '{niche}' sem destino no WhatsApp: {offer.title}")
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
    async def _recent_titles(niche: str, now: datetime | None = None) -> list[tuple[str, str, str]]:
        """(fonte, item, título) agendados/publicados no nicho nos últimos NEAR_DUPLICATE_DAYS dias."""
        since = (now or datetime.now(UTC)) - timedelta(days=settings.near_duplicate_days)
        async with AsyncSession(engine) as session:
            rows = (await session.execute(
                select(ScheduledPost.source, ScheduledPost.item_id, ScheduledPost.product_name).where(
                    ScheduledPost.niche == niche,
                    ScheduledPost.destination == "telegram",
                    ScheduledPost.status.in_(("pending", "awaiting_approval", "sending", "published")),
                    ScheduledPost.created_at >= since,
                )
            )).all()
        return [(src, item or "", title) for src, item, title in rows]

    # --- Ciclo principal ---
    async def run(self, dry_run: bool = False, now: datetime | None = None) -> int:
        """Um ciclo: descobre → score → promoção → cupom → link → copy → agenda."""
        niche = random.choice(sorted(settings.telegram_channels))
        topic = random.choice(NICHES[niche])
        logger.info(f"🎲 Nicho: {niche} | keyword: {topic}")

        adapter = self._next_discovery_adapter()
        try:
            offers = await adapter.search_offers(topic)
        except MarketplaceError as exc:
            logger.error(f"Falha ao buscar ofertas ({adapter.source}): {exc}")
            await record_marketplace_result(adapter.source, ok=False, error=str(exc), code=exc.code)
            return 0
        await record_marketplace_result(adapter.source, ok=True)
        if not dry_run:
            # Todo resultado vira observação de preço ANTES de qualquer filtro.
            await record_observations(offers, niche=niche, now=now)

        logger.info(f"🔎 {len(offers)} produtos encontrados no nicho '{topic}' ({adapter.source})")

        # Melhores primeiro; para ao atingir o máximo por ciclo e pula quase
        # duplicados (o mesmo produto costuma vir de lojas diferentes com
        # títulos parecidos), no ciclo e entre os posts recentes do nicho.
        offers.sort(key=score_offer, reverse=True)
        scheduled = 0
        seen: list[tuple[str, str, str]] = await self._recent_titles(niche, now)
        for offer in offers:
            if scheduled >= settings.max_posts_per_cycle:
                break
            # Só compara com OUTROS itens: o próprio item é decidido pelo cooldown
            # (que permite republicar com queda real).
            others = [title for src, item, title in seen if (src, item) != (offer.source, offer.item_id)]
            dup = find_near_duplicate(offer.title, others, settings.near_duplicate_threshold)
            if dup:
                logger.info(f"[SKIP] Quase duplicado ({dup[1]:.2f}) de '{dup[0][:60]}': {offer.title}")
                continue
            try:
                if await self._process_offer(offer, niche, dry_run=dry_run, now=now):
                    scheduled += 1
                    seen.append((offer.source, offer.item_id, offer.title))
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Erro ao processar {offer.title}: {exc}")

        verb = "simulado(s)" if dry_run else "agendado(s)"
        logger.info(f"✅ Ciclo concluído: {scheduled} produto(s) {verb}.")
        return scheduled

    # --- Mercado Livre manual (/ml) ---
    async def add_manual_offer(self, entry: ManualEntry, now: datetime | None = None) -> str:
        """Oferta manual pelo MESMO fluxo: histórico de preço, cooldown, fila e aprovação."""
        now = now or datetime.now(UTC)
        offer = entry.offer
        await record_observations([offer], niche=entry.niche, now=now)
        if entry.coupon_code:
            # Veio do admin autenticado: entra ativo, preso a este item, com validade.
            await add_coupon(
                entry.coupon_code, entry.coupon_valid_until, source=offer.source,
                item_id=offer.item_id, niche=entry.niche, now=now, status="active",
            )
        warnings: list[str] = []
        if entry.id_from_hash:
            warnings.append(
                "⚠️ Sem código MLB: o histórico de preço deste produto fica preso a este link. "
                "Informe 'mlb MLB...' ou a URL do anúncio para acumular histórico."
            )
            similar = await self._similar_manual_post(offer, entry.niche, now)
            if similar is not None:
                warnings.append(
                    f"⚠️ Este título parece o mesmo produto do post #{similar}; "
                    "use 'mlb MLB...' para unificar o histórico."
                )
        if await self._process_offer(offer, entry.niche, now=now, curated=True):
            status = "aguardando aprovação" if settings.require_approval else "na fila de publicação"
            head = f"✅ Oferta do Mercado Livre agendada: post #{self.last_post_id} ({status}), nicho {entry.niche}."
        else:
            head = f"Não agendei: {getattr(self, 'last_skip_reason', None) or 'filtro do agente'}."
        return "\n".join([head, *warnings])

    @staticmethod
    async def _similar_manual_post(offer: Offer, niche: str, now: datetime) -> int | None:
        """Post recente do ML no nicho com título parecido e OUTRO id (provável mesmo produto)."""
        since = now - timedelta(days=settings.near_duplicate_days)
        async with AsyncSession(engine) as session:
            rows = (await session.execute(
                select(ScheduledPost.id, ScheduledPost.item_id, ScheduledPost.product_name).where(
                    ScheduledPost.source == offer.source,
                    ScheduledPost.niche == niche,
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
    @staticmethod
    def niche_for(offer: Offer) -> str | None:
        """Nicho (com canal) cujas keywords mais aparecem no título. Só roteia; não decide relâmpago."""
        title = set(offer.title.lower().split())
        best, best_hits = None, 0
        for niche in sorted(settings.telegram_channels):
            words = {w for kw in NICHES.get(niche, []) for w in kw.lower().split() if len(w) > 3}
            hits = len(title & words)
            if hits > best_hits:
                best, best_hits = niche, hits
        return best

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
            niche = self.niche_for(offer)
            if niche is None:
                logger.info(f"⚡ [SKIP] Relâmpago sem nicho com canal: {offer.title}")
                continue
            try:
                if await self._process_offer(offer, niche, dry_run=dry_run, now=now):
                    scheduled += 1
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Erro ao processar relâmpago {offer.title}: {exc}")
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
            f"🚀 AGENTE DE MARKETING DE AFILIADOS — ATIVO | nichos com canal: "
            f"{sorted(settings.telegram_channels)}"
        )

        if dry_run:
            try:
                await self.run(dry_run=True)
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
        try:
            while True:
                try:
                    await self.run()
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
