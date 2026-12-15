"""WhatsAppQueueSink: fila ASSISTIDA do WhatsApp (nada é enviado ao WhatsApp).

1. ``send(post)`` só enfileira o item (``status="wa_queued"``); não há envio
   post a post.
2. ``close_due_batches(now)``: nos horários WHATSAPP_DIGEST_HOURS (hora local),
   fecha no máximo um lote por nicho por horário, com até WHATSAPP_DIGEST_SIZE
   itens (os mais antigos), título e rodapé fixos.
3. ``deliver_pending(now)``: manda cada lote fechado ao ADMIN_CHAT_ID no
   Telegram: uma mensagem com o texto num bloco copiável e, logo abaixo, a
   imagem de cada oferta. O lote vira ``delivered_admin``.
4. O admin cola no Canal do WhatsApp e responde ``/feito <lote>`` ao bot
   (``core/admin_bot.py``), que marca o lote como ``posted``.

Atribuição: cada item tem link curto próprio com sub_ids ["wa", nicho,
"p<id>"], separado do post do Telegram (["tg", ...]).
"""
from __future__ import annotations

import html
import json
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from loguru import logger
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import group_label
from config.settings import engine, settings
from models.db import ScheduledPost, WhatsAppBatch
from services.sinks.base import Sink
from services.telegram import TelegramError, TelegramService
from services.whatsapp_format import build_digest

QUEUED, BATCHED = "wa_queued", "wa_batched"
TELEGRAM_TEXT_LIMIT = 4096


def _utc(dt: datetime | None) -> datetime | None:
    if dt is None or dt.tzinfo is not None:
        return dt
    return dt.replace(tzinfo=UTC)


def digest_slot(now: datetime) -> str | None:
    """'2026-11-28T13' se ``now`` (hora local) é um horário de fechamento; senão None."""
    local = now.astimezone(ZoneInfo(settings.timezone))
    if local.hour not in settings.whatsapp_digest_hours:
        return None
    return local.strftime("%Y-%m-%dT%H")


def digest_title(niche: str, now: datetime) -> str:
    local = now.astimezone(ZoneInfo(settings.timezone))
    return settings.whatsapp_digest_title.format(nicho=group_label(niche), data=local.strftime("%d/%m"))


class WhatsAppQueueSink(Sink):
    name = "whatsapp_queue"

    def __init__(self, telegram: TelegramService, admin_chat_id: str | None = None):
        self.telegram = telegram
        self.admin_chat_id = settings.admin_chat_id if admin_chat_id is None else admin_chat_id
        if not self.admin_chat_id:
            raise ValueError("WhatsAppQueueSink precisa de ADMIN_CHAT_ID")

    # --- 1. enfileirar ---
    async def send(self, post: ScheduledPost) -> int | None:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await session.execute(
                update(ScheduledPost).where(ScheduledPost.id == post.id).values(status=QUEUED)
            )
            await session.commit()
        return None

    # --- 2. fechar lotes ---
    async def close_due_batches(self, now: datetime) -> list[int]:
        slot = digest_slot(now)
        if slot is None:
            return []
        cutoff = now - timedelta(hours=settings.whatsapp_item_ttl_hours)
        created: list[int] = []
        async with AsyncSession(engine, expire_on_commit=False) as session:
            # Itens velhos ou com cupom vencido não entram em lote.
            await session.execute(
                update(ScheduledPost)
                .where(ScheduledPost.status == QUEUED, ScheduledPost.created_at < cutoff)
                .values(status="expired")
            )
            await session.execute(
                update(ScheduledPost)
                .where(
                    ScheduledPost.status == QUEUED,
                    ScheduledPost.coupon_code.is_not(None),
                    ScheduledPost.coupon_valid_until <= now,
                )
                .values(status="expired")
            )
            await session.commit()

            niches = (await session.execute(
                select(ScheduledPost.niche).where(ScheduledPost.status == QUEUED).distinct()
            )).scalars().all()
            for niche in sorted(n for n in niches if n):
                exists = (await session.execute(
                    select(WhatsAppBatch.id).where(WhatsAppBatch.niche == niche, WhatsAppBatch.slot == slot)
                )).first()
                if exists:
                    continue
                items = (await session.execute(
                    select(ScheduledPost)
                    .where(ScheduledPost.status == QUEUED, ScheduledPost.niche == niche)
                    .order_by(ScheduledPost.created_at, ScheduledPost.id)
                    .limit(settings.whatsapp_digest_size)
                )).scalars().all()
                if not items:
                    continue
                text = build_digest(
                    digest_title(niche, now), settings.whatsapp_digest_footer, [i.caption for i in items]
                )
                batch = WhatsAppBatch(niche=niche, slot=slot, text=text, item_count=len(items), created_at=now)
                session.add(batch)
                try:
                    await session.flush()
                except IntegrityError:  # pragma: no cover - corrida improvável
                    await session.rollback()
                    continue
                for item in items:
                    item.status = BATCHED
                    item.batch_id = batch.id
                await session.commit()
                created.append(batch.id)
                logger.info(f"🗂️ Lote WhatsApp #{batch.id} fechado: {niche}, {len(items)} oferta(s)")
        return created

    # --- 3. entregar ao admin ---
    def _admin_texts(self, batch: WhatsAppBatch, items: list[ScheduledPost]) -> list[str]:
        """Mensagens ao admin: texto do lote num bloco copiável (<pre>).

        Se não couber em uma mensagem (4096), manda um bloco por oferta, na
        ordem em que devem ser colados.
        """
        header = (
            f"📦 <b>Lote #{batch.id}</b> · {html.escape(batch.niche)} · {batch.item_count} oferta(s)\n"
            "Toque no bloco abaixo para copiar e cole no Canal do WhatsApp. "
            f"Depois responda <code>/feito {batch.id}</code>."
        )
        single = f"{header}\n\n<pre>{html.escape(batch.text)}</pre>"
        if len(single) <= TELEGRAM_TEXT_LIMIT:
            return [single]
        return [f"{header}\n(lote longo: cole os blocos na ordem)"] + [
            f"<pre>{html.escape(item.caption)}</pre>" for item in items
        ]

    async def _claim(self, batch_id: int) -> bool:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            result = await session.execute(
                update(WhatsAppBatch)
                .where(WhatsAppBatch.id == batch_id, WhatsAppBatch.status == "closed")
                .values(status="delivering")
            )
            await session.commit()
        return result.rowcount == 1

    async def deliver_pending(self, now: datetime) -> list[int]:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            batches = (await session.execute(
                select(WhatsAppBatch).where(WhatsAppBatch.status == "closed").order_by(WhatsAppBatch.id)
            )).scalars().all()
            for b in batches:
                session.expunge(b)

        delivered: list[int] = []
        for batch in batches:
            if not await self._claim(batch.id):
                continue
            async with AsyncSession(engine, expire_on_commit=False) as session:
                items = (await session.execute(
                    select(ScheduledPost).where(ScheduledPost.batch_id == batch.id).order_by(ScheduledPost.id)
                )).scalars().all()
            message_ids: list[int] = []
            try:
                for text in self._admin_texts(batch, items):
                    message_ids.append(await self.telegram.send_message(self.admin_chat_id, text))
            except TelegramError as exc:
                # Só o admin recebe; reenviar no máximo duplica mensagens no chat dele.
                await self._set(batch.id, status="closed")
                logger.error(f"Lote #{batch.id}: falha ao entregar ao admin ({exc}); tenta de novo depois")
                continue
            # Fotos são complemento: uma foto inválida não faz o texto ser reenviado.
            for k, item in enumerate(items, 1):
                if not item.image_url:
                    continue
                try:
                    message_ids.append(await self.telegram.send_photo(
                        self.admin_chat_id, item.image_url,
                        f"Lote #{batch.id} · oferta {k}/{len(items)}: {html.escape(item.product_name[:80])}",
                    ))
                except TelegramError as exc:
                    logger.warning(f"Lote #{batch.id}: foto da oferta {k} não foi entregue ({exc})")
            await self._set(
                batch.id, status="delivered_admin", delivered_at=now, admin_message_ids=json.dumps(message_ids)
            )
            delivered.append(batch.id)
            logger.success(f"📨 Lote #{batch.id} entregue ao admin")
        return delivered

    @staticmethod
    async def _set(batch_id: int, **values) -> None:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await session.execute(update(WhatsAppBatch).where(WhatsAppBatch.id == batch_id).values(**values))
            await session.commit()

    async def recover_interrupted(self) -> None:
        """Lote preso em ``delivering`` (processo caiu) volta para ``closed``."""
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await session.execute(
                update(WhatsAppBatch).where(WhatsAppBatch.status == "delivering").values(status="closed")
            )
            await session.commit()

    async def process(self, now: datetime | None = None) -> None:
        now = now or datetime.now(UTC)
        await self.close_due_batches(now)
        await self.deliver_pending(now)


async def mark_batch_posted(batch_id: int, now: datetime | None = None) -> str:
    """``/feito``: delivered_admin → posted. Retorna o resultado em texto curto."""
    now = now or datetime.now(UTC)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        batch = await session.get(WhatsAppBatch, batch_id)
        if batch is None:
            return "não existe"
        if batch.status == "posted":
            return "já estava marcado"
        if batch.status != "delivered_admin":
            return f"ainda não foi entregue ({batch.status})"
        batch.status = "posted"
        batch.posted_at = now
        await session.execute(
            update(ScheduledPost)
            .where(ScheduledPost.batch_id == batch_id)
            .values(status="published", posted_at=now)
        )
        await session.commit()
    return "ok"
