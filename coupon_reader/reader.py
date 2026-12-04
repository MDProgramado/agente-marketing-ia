"""Escuta do canal: lógica sem Telethon (o cliente é injetado; os testes usam um falso).

Métodos do cliente usados (todos de LEITURA ou de conexão): ``connect``,
``is_user_authorized``, ``get_dialogs`` (preenche o cache de entidades da
sessão em string), ``add_event_handler``, ``iter_messages``,
``run_until_disconnected``, ``is_connected`` e ``disconnect``. Nada que envie
mensagem ou entre em chat.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from coupon_reader.store import MessageStore

log = logging.getLogger("coupon_reader")

HEARTBEAT_SECONDS = 60
RETRY_MIN_SECONDS = 5
RETRY_MAX_SECONDS = 300


class SessionInvalid(RuntimeError):
    """A sessão não está autorizada (expirou, foi encerrada ou é de outro api_id)."""


def message_text(message: Any) -> str:
    """Texto da mensagem (ou legenda de mídia); a mídia em si é ignorada."""
    text = getattr(message, "message", None)
    return text if isinstance(text, str) else ""


class CouponReader:
    def __init__(self, client: Any, channel_id: int, store: MessageStore, backfill: int = 30) -> None:
        self.client = client
        self.channel_id = channel_id
        self.store = store
        self.backfill_limit = backfill

    def save(self, message: Any) -> bool:
        text = message_text(message)
        if not text.strip():
            return False
        date = getattr(message, "date", None)
        if not isinstance(date, datetime):
            date = datetime.now(UTC)
        saved = self.store.save(int(message.id), date, text)
        if saved:
            log.info("mensagem %s gravada no inbox", message.id)
        return saved

    async def backfill(self) -> int:
        """Últimas N mensagens do canal (as que chegaram com o leitor parado).

        O Telegram devolve da mais nova para a mais antiga; grava da mais antiga
        para a mais nova, por causa do maior id já gravado (``MessageStore``).
        """
        if self.backfill_limit <= 0:
            return 0
        messages = [m async for m in self.client.iter_messages(self.channel_id, limit=self.backfill_limit)]
        return sum(self.save(m) for m in sorted(messages, key=lambda m: int(m.id)))

    async def on_new_message(self, event: Any) -> None:
        # O filtro do evento já restringe ao canal; conferir de novo não custa.
        if getattr(event, "chat_id", None) != self.channel_id:
            return
        try:
            self.save(event.message)
        except OSError as exc:
            log.error("falha ao gravar a mensagem no inbox (%s)", type(exc).__name__)


async def heartbeat_loop(client: Any, store: MessageStore, interval: float = HEARTBEAT_SECONDS) -> None:
    """Atualiza o heartbeat enquanto o cliente estiver conectado."""
    while True:
        if client.is_connected():
            try:
                store.heartbeat()
            except OSError as exc:
                log.error("falha ao gravar o heartbeat (%s)", type(exc).__name__)
        await asyncio.sleep(interval)


async def run_session(
    client: Any,
    channel_id: int,
    store: MessageStore,
    new_message_event: Any,
    *,
    backfill: int = 30,
    heartbeat_seconds: float = HEARTBEAT_SECONDS,
) -> None:
    """Uma conexão: autoriza, registra o handler, lê o atraso e escuta até cair."""
    await client.connect()
    if not await client.is_user_authorized():
        raise SessionInvalid
    # Sessão em string não guarda entidades: sem isso o id do canal não resolve.
    await client.get_dialogs()
    reader = CouponReader(client, channel_id, store, backfill)
    # Handler antes do backfill: nada que chegue no meio se perde (o id repetido é ignorado).
    client.add_event_handler(reader.on_new_message, new_message_event)
    saved = await reader.backfill()
    log.info("conectado; %s mensagem(ns) nova(s) no backfill", saved)
    store.heartbeat()
    beat = asyncio.create_task(heartbeat_loop(client, store, heartbeat_seconds))
    try:
        await client.run_until_disconnected()
    finally:
        beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await beat


async def serve(
    make_client: Callable[[], Any],
    make_event: Callable[[], Any],
    channel_id: int,
    store: MessageStore,
    *,
    backfill: int = 30,
    heartbeat_seconds: float = HEARTBEAT_SECONDS,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    max_rounds: int | None = None,
) -> None:
    """Conecta e reconecta para sempre (backoff exponencial). SessionInvalid sobe."""
    store.ensure()
    delay = RETRY_MIN_SECONDS
    rounds = 0
    while max_rounds is None or rounds < max_rounds:
        rounds += 1
        client = make_client()
        try:
            await run_session(client, channel_id, store, make_event(),
                              backfill=backfill, heartbeat_seconds=heartbeat_seconds)
            delay = RETRY_MIN_SECONDS
            log.warning("desconectado do Telegram; reconectando em %ss", delay)
        except SessionInvalid:
            raise
        except Exception as exc:  # noqa: BLE001 - rede/Telegram: tenta de novo
            # Só o tipo: a mensagem pode trazer detalhes da conexão.
            log.error("falha na conexão (%s); nova tentativa em %ss", type(exc).__name__, delay)
        finally:
            with contextlib.suppress(Exception):
                await client.disconnect()
        await sleep(delay)
        delay = min(delay * 2, RETRY_MAX_SECONDS)
