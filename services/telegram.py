"""Envio de posts ao Telegram (Bot API): foto do produto + legenda.

Política de retry pensada para nunca duplicar um post:
  * re-tenta só quando a requisição comprovadamente não chegou ao Telegram
    (falha de conexão) ou quando o Telegram respondeu 429 (rate limit);
  * timeout de leitura NÃO é re-tentado: o Telegram pode ter recebido e
    publicado a mensagem, e reenviar duplicaria o post.

O token do bot fica na URL da API, então mensagens de erro nunca incluem a
URL nem a exceção crua do httpx (que a contém).
"""
from __future__ import annotations

import asyncio
from typing import Any

import httpx
from loguru import logger

from config.settings import settings

MAX_ATTEMPTS = 3
MAX_RETRY_AFTER_SECONDS = 60


class TelegramError(RuntimeError):
    """Falha ao publicar no Telegram (mensagem sem token).

    ``uncertain=True`` quando não dá para saber se o Telegram publicou
    (ex.: timeout de leitura): o post não deve ser reenviado automaticamente.
    """

    def __init__(self, message: str, *, uncertain: bool = False):
        super().__init__(message)
        self.uncertain = uncertain


class TelegramService:
    """Cliente mínimo da Telegram Bot API."""

    def __init__(self, http_client: httpx.AsyncClient, token: str | None = None):
        self.http_client = http_client
        self._token = token or settings.telegram_bot_token

    async def _call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"https://api.telegram.org/bot{self._token}/{method}"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = await self.http_client.post(url, json=payload, timeout=30.0)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt == MAX_ATTEMPTS:
                    raise TelegramError(f"{method}: falha de conexão ({type(exc).__name__})") from None
                await asyncio.sleep(2 ** attempt)
                continue
            except httpx.HTTPError as exc:
                # Timeout de leitura etc.: estado desconhecido, não re-tenta.
                raise TelegramError(
                    f"{method}: {type(exc).__name__} (envio incerto)", uncertain=True
                ) from None

            try:
                body = response.json()
            except ValueError:
                body = {}

            if response.status_code == 429 and attempt < MAX_ATTEMPTS:
                retry_after = (body.get("parameters") or {}).get("retry_after", 5)
                wait = min(float(retry_after), MAX_RETRY_AFTER_SECONDS)
                logger.warning(f"Telegram 429 em {method}; aguardando {wait:.0f}s")
                await asyncio.sleep(wait)
                continue

            if response.status_code >= 400 or not body.get("ok"):
                description = body.get("description") or f"HTTP {response.status_code}"
                # 5xx: o Telegram pode ter publicado antes de falhar.
                raise TelegramError(f"{method}: {description}", uncertain=response.status_code >= 500)
            return body.get("result") or {}
        raise TelegramError(f"{method}: tentativas esgotadas")

    async def send_photo(self, chat_id: str, photo_url: str, caption: str) -> int:
        """Publica foto (por URL) com legenda HTML. Retorna o message_id."""
        result = await self._call(
            "sendPhoto",
            {
                "chat_id": chat_id,
                "photo": photo_url,
                # Limite de 1024 é sobre o texto visível; quem garante é
                # services.caption.build_post_caption (cortar HTML quebraria tags).
                "caption": caption,
                "parse_mode": "HTML",
            },
        )
        return int(result.get("message_id", 0))

    async def get_updates(self, offset: int | None = None, timeout: int = 25) -> list[dict[str, Any]]:
        """Long polling de mensagens recebidas pelo bot (comandos do admin)."""
        payload: dict[str, Any] = {"timeout": timeout, "allowed_updates": ["message"]}
        if offset is not None:
            payload["offset"] = offset
        result = await self._call_with_timeout("getUpdates", payload, timeout + 10)
        return result if isinstance(result, list) else []

    async def _call_with_timeout(self, method: str, payload: dict[str, Any], timeout: float) -> Any:
        url = f"https://api.telegram.org/bot{self._token}/{method}"
        try:
            response = await self.http_client.post(url, json=payload, timeout=timeout)
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TelegramError(f"{method}: {type(exc).__name__}") from None
        if response.status_code >= 400 or not body.get("ok"):
            raise TelegramError(f"{method}: {body.get('description') or response.status_code}")
        return body.get("result")

    async def send_message(self, chat_id: str, text: str) -> int:
        """Publica mensagem de texto HTML. Retorna o message_id."""
        result = await self._call(
            "sendMessage",
            {"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        )
        return int(result.get("message_id", 0))
