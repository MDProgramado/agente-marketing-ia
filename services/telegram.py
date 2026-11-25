"""Serviço de notificações via Telegram Bot API."""
import os
from typing import Optional

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings
from models.schemas import ProductOpportunity


class TelegramService:
    """Envia vídeos e mensagens via Telegram Bot API."""

    def __init__(self, http_client: httpx.AsyncClient):
        self.http_client = http_client
        self.base_url = f"https://api.telegram.org/bot{settings.telegram_bot_token}"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
    async def send_video(
        self,
        product: ProductOpportunity,
        video_path: str,
        custom_caption: Optional[str] = None,
    ) -> bool:
        """Envia vídeo com legenda para o Telegram. Retorna True se sucesso."""
        caption = custom_caption or self._build_caption(product)

        if not video_path or not os.path.exists(video_path):
            logger.warning(f"Nenhum vídeo válido para enviar: {video_path}")
            return False

        # Verificar tamanho (Telegram aceita até 50MB)
        size_mb = os.path.getsize(video_path) / (1024 * 1024)
        if size_mb > settings.max_video_size_mb:
            logger.error(
                f"Vídeo muito grande para Telegram ({size_mb:.1f}MB > {settings.max_video_size_mb}MB)"
            )
            return False

        try:
            logger.info(f"📤 Enviando vídeo para Telegram ({size_mb:.1f}MB)...")
            with open(video_path, "rb") as v:
                response = await self.http_client.post(
                    f"{self.base_url}/sendVideo",
                    data={
                        "chat_id": settings.telegram_chat_id,
                        "caption": caption,
                        "parse_mode": "Markdown",
                    },
                    files={"video": v},
                    timeout=120.0,
                )
                response.raise_for_status()
            logger.success(f"✅ Alerta enviado: {product.product_name}")
            return True

        except Exception as e:
            logger.error(f"Erro Telegram: {e}")
            raise  # Re-raise para o retry do tenacity

    async def send_message(self, text: str) -> bool:
        """Envia mensagem de texto simples."""
        try:
            response = await self.http_client.post(
                f"{self.base_url}/sendMessage",
                json={
                    "chat_id": settings.telegram_chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                },
            )
            response.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Erro ao enviar mensagem Telegram: {e}")
            return False

    @staticmethod
    def _build_caption(product: ProductOpportunity) -> str:
        """Monta a legenda padrão para o Telegram."""
        link = f"\n🔗 [Ver Oferta]({product.source_url})" if product.source_url else ""
        return (
            f"🎬 **{product.product_name.upper()}**\n"
            f"🔥 Score: {product.virality_score}/100\n\n"
            f"🎯 {product.marketing_hook}\n"
            f"🏷️ `{' '.join(product.hashtags[:5])}`"
            f"{link}"
        )
