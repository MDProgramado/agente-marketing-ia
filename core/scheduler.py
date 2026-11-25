"""Scheduler — processa posts agendados e publica de verdade."""
import asyncio
import os
from datetime import datetime, timezone

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import ScheduledPost
from models.schemas import ProductOpportunity
from services.telegram import TelegramService


class SchedulerService:
    """Processa posts agendados e executa a publicação real."""

    def __init__(self, telegram: TelegramService):
        self.telegram = telegram

    async def process_pending_posts(self):
        """Busca posts pendentes cujo horário já passou e publica via Telegram."""
        now = datetime.now(timezone.utc)

        async with AsyncSession(engine) as session:
            result = await session.execute(
                select(ScheduledPost)
                .where(
                    ScheduledPost.status == "pending",
                    ScheduledPost.scheduled_time <= now,
                )
            )
            posts = result.scalars().all()

            for post in posts:
                logger.info(f"📢 Publicando post agendado: {post.product_name}")

                # Lê a legenda do arquivo
                caption = self._read_caption(post.caption_file)

                # Monta um ProductOpportunity mínimo para o Telegram
                product = ProductOpportunity(
                    product_name=post.product_name,
                    virality_score=0,
                    target_audience="",
                    marketing_hook="",
                    visual_prompt="",
                    hashtags=[],
                    source_url=post.affiliate_link,
                )

                # Publica de verdade via Telegram
                success = await self.telegram.send_video(
                    product=product,
                    video_path=post.video_path,
                    custom_caption=caption,
                )

                if success:
                    post.status = "published"
                    post.posted_at = now
                    logger.success(f"✅ Post publicado: {post.product_name}")
                else:
                    post.status = "failed"
                    logger.error(f"❌ Falha ao publicar: {post.product_name}")

                await session.commit()

    async def run_loop(self):
        """Loop infinito que checa posts pendentes a cada intervalo."""
        while True:
            try:
                await self.process_pending_posts()
            except Exception as e:
                logger.error(f"Erro no scheduler: {e}")
            await asyncio.sleep(settings.scheduler_interval_seconds)

    @staticmethod
    def _read_caption(caption_file: str) -> str:
        """Lê a legenda do arquivo. Retorna string vazia se falhar."""
        try:
            if caption_file and os.path.exists(caption_file):
                with open(caption_file, "r", encoding="utf-8") as f:
                    return f.read().strip()
        except Exception as e:
            logger.warning(f"Erro ao ler legenda {caption_file}: {e}")
        return ""
