"""Scheduler — publica no Telegram os posts agendados, no máximo uma vez.

Garantia de idempotência (at-most-once):
  1. o post é "reivindicado" com um UPDATE condicional
     ``status='pending' → 'sending'`` e só quem afetou 1 linha envia;
     isso é commitado ANTES de chamar o Telegram;
  2. depois do envio vira ``published`` (com message_id), ``failed``
     (comprovadamente não enviado) ou ``unknown`` (pode ter sido enviado);
  3. no boot, posts presos em ``sending`` (processo morreu no meio) viram
     ``unknown`` e NUNCA são reenviados automaticamente.

Duas pistas por canal, no máximo um post por canal por rodada:
  * relâmpago (``deal_kind="flash"``): prioridade; só sai se faltar pelo menos
    FLASH_MIN_REMAINING_MINUTES para ``deal_ends_at``; expira por
    ``deal_ends_at`` (não pelo TTL); limite próprio FLASH_MAX_POSTS_PER_DAY e
    fora do limite diário/intervalo da fila normal;
  * normal: no máximo MAX_POSTS_PER_CHANNEL_PER_DAY por dia (no fuso
    configurado) e intervalo mínimo entre posts normais.
As duas respeitam a janela de horário de postagem.

Os posts dos grupos do WhatsApp (WHATSAPP_MODE=waha) usam os mesmos status, mas
saem pelo ``WahaGroupSink``, com laço e limites próprios; aqui eles só expiram
(WHATSAPP_ITEM_TTL_HOURS, cupom vencido, relâmpago).
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger
from sqlalchemy import func, or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from core.sent import record_sent
from models.db import ChannelPause, ScheduledPost
from services.sinks.base import Sink
from services.sinks.telegram import TelegramSink
from services.telegram import TelegramError, TelegramService

FLASH = "flash"

# Status que contam para o limite diário/intervalo (saíram ou podem ter saído).
_COUNTED = ("sending", "published", "unknown")


def _utc(dt: datetime | None) -> datetime | None:
    """SQLite devolve datetime sem fuso; tudo é gravado em UTC."""
    if dt is None or dt.tzinfo is not None:
        return dt
    return dt.replace(tzinfo=UTC)


def in_posting_window(now: datetime, start: int, end: int, tz: str) -> bool:
    """True se ``now`` está em [start, end) no fuso ``tz`` (aceita virar a noite)."""
    hour = now.astimezone(ZoneInfo(tz)).hour
    if start == end:
        return True
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def window_end(now: datetime, start: int, end: int, tz: str) -> datetime:
    """Fim (UTC) da janela de postagem em que ``now`` está (supõe ``now`` dentro dela).

    Janela que vira a noite (start > end) termina no dia seguinte; start == end
    (o dia todo) termina à meia-noite local.
    """
    local = now.astimezone(ZoneInfo(tz))
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    if start == end:
        return (midnight + timedelta(days=1)).astimezone(UTC)
    end_today = midnight + timedelta(hours=end)
    if start > end and local.hour >= start:
        end_today += timedelta(days=1)
    return end_today.astimezone(UTC)


def window_start(now: datetime, start: int, end: int, tz: str) -> datetime:
    """Início (UTC) da janela de postagem em que ``now`` está (supõe ``now`` dentro dela).

    Janela que vira a noite (start > end) começou no dia anterior quando ``now``
    já passou da meia-noite; start == end (o dia todo) começa à meia-noite local.
    """
    local = now.astimezone(ZoneInfo(tz))
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    if start == end:
        return midnight.astimezone(UTC)
    begin = midnight + timedelta(hours=start)
    if start > end and local.hour < end:
        begin -= timedelta(days=1)
    return begin.astimezone(UTC)


def start_of_local_day(now: datetime, tz: str) -> datetime:
    local = now.astimezone(ZoneInfo(tz))
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(UTC)


class SchedulerService:
    """Processa posts pendentes respeitando limites por canal."""

    def __init__(self, telegram: TelegramService, whatsapp=None, sink: Sink | None = None):
        self.telegram = telegram
        # Geração e entrega separadas: o scheduler só decide QUANDO; o sink entrega.
        self.sink: Sink = sink or TelegramSink(telegram)
        # WhatsAppQueueSink opcional (lotes para o admin), processado no mesmo loop.
        self.whatsapp = whatsapp

    # --- Manutenção ---
    async def recover_interrupted(self) -> int:
        """Posts do Telegram presos em ``sending`` viram ``unknown`` (não reenvia).

        Os do WhatsApp ficam com o laço do WahaGroupSink: aqui, um deles pode estar saindo agora.
        """
        async with AsyncSession(engine) as session:
            result = await session.execute(
                update(ScheduledPost)
                .where(ScheduledPost.status == "sending", ScheduledPost.destination == "telegram")
                .values(status="unknown")
            )
            await session.commit()
        if result.rowcount:
            logger.warning(
                f"⚠️ {result.rowcount} post(s) interrompidos durante o envio marcados como 'unknown'; "
                "confira no canal antes de reenviar manualmente."
            )
        return result.rowcount or 0

    async def expire_stale(self, now: datetime) -> int:
        limit = now - timedelta(hours=settings.pending_ttl_hours)
        async with AsyncSession(engine) as session:
            # TTL só vale para a fila normal; relâmpago expira pelo deal_ends_at.
            result = await session.execute(
                update(ScheduledPost)
                .where(
                    ScheduledPost.status == "pending",
                    ScheduledPost.destination == "telegram",
                    ScheduledPost.deal_kind != FLASH,
                    # scheduled_time: renovado no approve_post (prazo conta da aprovação).
                    ScheduledPost.scheduled_time < limit,
                )
                .values(status="expired")
            )
            # Grupos do WhatsApp têm prazo próprio (vale mesmo se o modo voltou para "fila").
            wa_limit = now - timedelta(hours=settings.whatsapp_item_ttl_hours)
            whatsapp = await session.execute(
                update(ScheduledPost)
                .where(
                    ScheduledPost.status == "pending",
                    ScheduledPost.destination == "whatsapp",
                    ScheduledPost.scheduled_time < wa_limit,
                )
                .values(status="expired")
            )
            # Rascunho parado há mais de 1 h (processo caiu no meio): libera o item.
            await session.execute(
                update(ScheduledPost)
                .where(ScheduledPost.status == "draft", ScheduledPost.created_at < now - timedelta(hours=1))
                .values(status="failed")
            )
            # Aprovação esquecida: o post e o item do WhatsApp ligado expiram juntos.
            approval_limit = now - timedelta(hours=settings.approval_ttl_hours)
            stale_ids = (await session.execute(
                select(ScheduledPost.id).where(
                    ScheduledPost.status == "awaiting_approval",
                    ScheduledPost.created_at < approval_limit,
                )
            )).scalars().all()
            if stale_ids:
                await session.execute(
                    update(ScheduledPost).where(ScheduledPost.id.in_(stale_ids)).values(status="expired")
                )
                await session.execute(
                    update(ScheduledPost)
                    .where(ScheduledPost.parent_post_id.in_(stale_ids), ScheduledPost.status == "wa_held")
                    .values(status="expired")
                )
            flash_cutoff = now + timedelta(minutes=settings.flash_min_remaining_minutes)
            flash = await session.execute(
                update(ScheduledPost)
                .where(
                    ScheduledPost.status == "pending",
                    ScheduledPost.deal_kind == FLASH,
                    or_(ScheduledPost.deal_ends_at.is_(None), ScheduledPost.deal_ends_at < flash_cutoff),
                )
                .values(status="expired")
            )
            # Post com cupom só sai com o cupom ainda válido: o vencido sai da fila
            # (status expired) antes de qualquer envio, com log.
            expired_coupon = (await session.execute(
                select(ScheduledPost.id, ScheduledPost.coupon_code).where(
                    ScheduledPost.status == "pending",
                    ScheduledPost.coupon_code.is_not(None),
                    or_(ScheduledPost.coupon_valid_until.is_(None), ScheduledPost.coupon_valid_until <= now),
                )
            )).all()
            # status == "pending" de novo: post aprovado/enviado entre o SELECT e o
            # UPDATE não é marcado como vencido.
            coupons = await session.execute(
                update(ScheduledPost)
                .where(
                    ScheduledPost.id.in_([post_id for post_id, _ in expired_coupon]),
                    ScheduledPost.status == "pending",
                )
                .values(status="expired")
            )
            await session.commit()
        for post_id, code in expired_coupon:
            logger.info(f"🎟️ Post {post_id} cancelado: cupom {code} venceu antes da publicação")
        return sum(r.rowcount or 0 for r in (result, whatsapp, flash, coupons))

    # --- Limites por canal (cada pista conta só os próprios posts) ---
    async def _flash_allows(self, session: AsyncSession, channel_id: str, now: datetime) -> bool:
        day_start = start_of_local_day(now, settings.timezone)
        sent_today = (await session.execute(
            select(func.count(ScheduledPost.id)).where(
                ScheduledPost.channel_id == channel_id,
                ScheduledPost.deal_kind == FLASH,
                ScheduledPost.status.in_(_COUNTED),
                ScheduledPost.sending_at >= day_start,
            )
        )).scalar()
        return sent_today < settings.flash_max_posts_per_day

    async def _channel_allows(self, session: AsyncSession, channel_id: str, now: datetime) -> bool:
        """Limite diário e intervalo mínimo da fila NORMAL (relâmpago não conta)."""
        day_start = start_of_local_day(now, settings.timezone)
        regular = (
            ScheduledPost.channel_id == channel_id,
            ScheduledPost.deal_kind != FLASH,
            ScheduledPost.status.in_(_COUNTED),
        )
        sent_today, last_sent = (await session.execute(
            select(
                func.count(ScheduledPost.id),
                func.max(ScheduledPost.sending_at),
            ).where(*regular, ScheduledPost.sending_at >= day_start)
        )).one()
        if sent_today >= settings.max_posts_per_channel_per_day:
            return False
        if last_sent is None:
            last_sent = (await session.execute(
                select(func.max(ScheduledPost.sending_at)).where(*regular)
            )).scalar()
        last_sent = _utc(last_sent)
        if last_sent and now - last_sent < timedelta(minutes=settings.min_minutes_between_posts):
            return False
        return True

    async def _claim(self, post_id: int, now: datetime) -> bool:
        """pending → sending de forma atômica. True só para quem reivindicou."""
        async with AsyncSession(engine) as session:
            result = await session.execute(
                update(ScheduledPost)
                .where(ScheduledPost.id == post_id, ScheduledPost.status == "pending")
                .values(status="sending", sending_at=now)
            )
            await session.commit()
        return result.rowcount == 1

    async def _send(self, post: ScheduledPost) -> int | None:
        return await self.sink.send(post)

    async def _finish(
        self, post_id: int, status: str, message_id: int | None = None, now: datetime | None = None
    ) -> None:
        when = now or datetime.now(UTC)
        async with AsyncSession(engine) as session:
            values: dict = {"status": status}
            if status == "published":
                values["posted_at"] = when
                values["telegram_message_id"] = message_id
            await session.execute(
                update(ScheduledPost).where(ScheduledPost.id == post_id).values(**values)
            )
            if status in ("published", "unknown"):
                # Só o que pode ter saído conta para o cooldown de republicação.
                post = await session.get(ScheduledPost, post_id)
                if post is not None:
                    await record_sent(session, post, when)
            await session.commit()

    async def _next_for_channel(self, channel_id: str, now: datetime) -> ScheduledPost | None:
        """Próximo post do canal: relâmpago tem prioridade; senão, a fila normal."""
        flash_cutoff = now + timedelta(minutes=settings.flash_min_remaining_minutes)
        async with AsyncSession(engine) as session:
            post = None
            if await self._flash_allows(session, channel_id, now):
                post = (await session.execute(
                    select(ScheduledPost)
                    .where(
                        ScheduledPost.channel_id == channel_id,
                        ScheduledPost.status == "pending",
                        ScheduledPost.deal_kind == FLASH,
                        ScheduledPost.scheduled_time <= now,
                        ScheduledPost.deal_ends_at >= flash_cutoff,
                    )
                    .order_by(ScheduledPost.deal_ends_at, ScheduledPost.id)  # o que acaba antes, primeiro
                    .limit(1)
                )).scalars().first()
            if post is None and await self._channel_allows(session, channel_id, now):
                post = (await session.execute(
                    select(ScheduledPost)
                    .where(
                        ScheduledPost.channel_id == channel_id,
                        ScheduledPost.status == "pending",
                        ScheduledPost.deal_kind != FLASH,
                        ScheduledPost.scheduled_time <= now,
                    )
                    .order_by(ScheduledPost.scheduled_time, ScheduledPost.id)
                    .limit(1)
                )).scalars().first()
            if post is not None:
                session.expunge(post)
            return post

    # --- Ciclo ---
    async def process_pending_posts(self, now: datetime | None = None) -> int:
        """Publica no máximo um post por canal por rodada. Retorna quantos saíram."""
        now = now or datetime.now(UTC)
        await self.expire_stale(now)
        if not in_posting_window(
            now, settings.posting_hours_start, settings.posting_hours_end, settings.timezone
        ):
            return 0

        known_channels = set(settings.telegram_channels.values())
        async with AsyncSession(engine) as session:
            channels = (await session.execute(
                select(ScheduledPost.channel_id).where(
                    ScheduledPost.status == "pending",
                    ScheduledPost.destination == "telegram",
                    ScheduledPost.scheduled_time <= now,
                ).distinct()
            )).scalars().all()

        async with AsyncSession(engine) as session:
            paused = set((await session.execute(
                select(ChannelPause.channel_id).where(ChannelPause.paused_until > now)
            )).scalars().all())

        published = 0
        for channel_id in channels:
            if channel_id in paused:
                continue
            if channel_id not in known_channels:
                logger.warning(f"Posts pendentes para canal fora de TELEGRAM_CHANNELS: {channel_id}")
                continue
            post = await self._next_for_channel(channel_id, now)
            if post is None:
                continue

            if not await self._claim(post.id, now):
                continue  # outro worker pegou

            try:
                message_id = await self._send(post)
            except TelegramError as exc:
                status = "unknown" if exc.uncertain else "failed"
                await self._finish(post.id, status, now=now)
                logger.error(f"❌ Post {post.id} ({post.product_name}) → {status}: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001
                await self._finish(post.id, "unknown", now=now)
                logger.error(f"❌ Post {post.id} erro inesperado no envio → unknown: {exc}")
                continue

            await self._finish(post.id, "published", message_id, now=now)
            published += 1
            logger.success(f"✅ Post {post.id} publicado em {channel_id}: {post.product_name}")
        return published

    @staticmethod
    def write_heartbeat() -> None:
        if settings.heartbeat_path:
            path = Path(settings.heartbeat_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(datetime.now(UTC).isoformat(), encoding="utf-8")

    async def run_loop(self):
        """Loop infinito: recupera interrompidos uma vez e checa pendentes a cada intervalo."""
        await self.recover_interrupted()
        if self.whatsapp is not None:
            await self.whatsapp.recover_interrupted()
        while True:
            try:
                await self.process_pending_posts()
                if self.whatsapp is not None:
                    await self.whatsapp.process()
                self.write_heartbeat()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Erro no scheduler: {exc}")
            await asyncio.sleep(settings.scheduler_interval_seconds)
