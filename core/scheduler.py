"""Scheduler — publica no Telegram os posts agendados pelo agente."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import ScheduledPost
from services.telegram import TelegramError, TelegramService


class SchedulerService:
    """Processa posts pendentes e executa a publicação real."""

    def __init__(self, telegram: TelegramService):
        self.telegram = telegram

    async def _publish(self, post: ScheduledPost) -> None:
        chat_id = settings.telegram_chat_id
        if post.image_url:
            await self.telegram.send_photo(chat_id, post.image_url, post.caption)
        else:
            await self.telegram.send_message(chat_id, post.caption)

    async def process_pending_posts(self) -> int:
        """Publica posts pendentes cujo horário já passou. Retorna quantos saíram."""
        now = datetime.now(timezone.utc)
        published = 0
        async with AsyncSession(engine) as session:
            result = await session.execute(
                select(ScheduledPost).where(
                    ScheduledPost.status == "pending",
                    ScheduledPost.scheduled_time <= now,
                )
            )
            for post in result.scalars().all():
                try:
                    await self._publish(post)
                except TelegramError as exc:
                    post.status = "failed"
                    logger.error(f"❌ Falha ao publicar {post.product_name}: {exc}")
                else:
                    post.status = "published"
                    post.posted_at = datetime.now(timezone.utc)
                    published += 1
                    logger.success(f"✅ Post publicado: {post.product_name}")
                await session.commit()
        return published

    async def run_loop(self):
        """Loop infinito que checa posts pendentes a cada intervalo."""
        while True:
            try:
                await self.process_pending_posts()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Erro no scheduler: {exc}")
            await asyncio.sleep(settings.scheduler_interval_seconds)
