"""Escuta do canal: lógica sem Telethon (o cliente é injetado; os testes usam um falso).

Métodos do cliente usados (todos de LEITURA ou de conexão): ``connect``,
``is_user_authorized``, ``iter_dialogs`` (acha o canal e preenche o cache de
entidades da sessão em string), ``add_event_handler``, ``iter_messages``,
``run_until_disconnected`` e ``disconnect``. Nada que envie mensagem ou entre
em chat.

Duas garantias além do evento de mensagem nova:
  * catch-up periódico: a cada POLL_SECONDS busca as mensagens com id maior
    que o último gravado. O auto-reconnect do Telethon v1 não recupera as
    mensagens publicadas durante a queda; o catch-up recupera;
  * heartbeat por atividade real: só é gravado quando essa busca responde.
    ``is_connected()`` continua True durante o auto-reconnect, então não serve
    como prova de que o leitor está recebendo.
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

POLL_SECONDS = 60
POLL_TIMEOUT_SECONDS = 60
CATCH_UP_LIMIT = 100
RETRY_MIN_SECONDS = 5
RETRY_MAX_SECONDS = 300


class SessionInvalid(RuntimeError):
    """A sessão não está autorizada (expirou, foi encerrada ou é de outro api_id)."""


class ChannelNotFound(RuntimeError):
    """A conta não está no canal COUPON_CHANNEL_ID (saiu, foi removida ou id errado)."""


def describe(exc: BaseException) -> str:
    """Descrição segura para log: nunca a mensagem crua da exceção (pode ter detalhes da conexão)."""
    if isinstance(exc, ChannelNotFound):
        return ("a conta não está no canal COUPON_CHANNEL_ID (entre pelo convite e confira o id com "
                "python -m coupon_reader.list_channels)")
    if isinstance(exc, asyncio.TimeoutError):
        return "o Telegram não respondeu a tempo"
    seconds = getattr(exc, "seconds", None)  # FloodWaitError e parecidos
    if isinstance(seconds, int) and not isinstance(seconds, bool):
        return f"{type(exc).__name__}: o Telegram pediu {seconds}s de espera"
    return type(exc).__name__


def wait_seconds(exc: BaseException) -> int:
    """Espera pedida pelo Telegram (FloodWait), ou 0."""
    seconds = getattr(exc, "seconds", None)
    return seconds if isinstance(seconds, int) and not isinstance(seconds, bool) else 0


def message_text(message: Any) -> str:
    """Texto da mensagem (ou legenda de mídia); a mídia em si é ignorada."""
    text = getattr(message, "message", None)
    return text if isinstance(text, str) else ""


async def resolve_channel(client: Any, channel_id: int) -> None:
    """Percorre as conversas só até achar o canal (não baixa a lista inteira).

    Sessão em string não guarda entidades: sem passar pelo diálogo, o id do
    canal não resolve em ``iter_messages`` nem no filtro do evento.
    """
    async for dialog in client.iter_dialogs():
        if dialog.id == channel_id:
            return
    raise ChannelNotFound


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

    def _save_in_order(self, messages: list[Any]) -> int:
        # O Telegram devolve da mais nova para a mais antiga; grava da mais
        # antiga para a mais nova, por causa do maior id já gravado (MessageStore).
        return sum(self.save(m) for m in sorted(messages, key=lambda m: int(m.id)))

    async def backfill(self) -> int:
        """Últimas N mensagens do canal (as que chegaram com o leitor parado)."""
        if self.backfill_limit <= 0:
            return 0
        messages = [m async for m in self.client.iter_messages(self.channel_id, limit=self.backfill_limit)]
        return self._save_in_order(messages)

    async def catch_up(self) -> int:
        """Mensagens depois do último id gravado. Sempre faz uma chamada real ao Telegram."""
        last = self.store.last_id()
        if not last:
            # Nada gravado ainda: só confirma que o canal responde (sem trazer antigas).
            _ = [m async for m in self.client.iter_messages(self.channel_id, limit=1)]
            return 0
        messages = [m async for m in self.client.iter_messages(self.channel_id, min_id=last, limit=CATCH_UP_LIMIT)]
        return self._save_in_order(messages)

    async def on_new_message(self, event: Any) -> None:
        # O filtro do evento já restringe ao canal; conferir de novo não custa.
        if getattr(event, "chat_id", None) != self.channel_id:
            return
        try:
            self.save(event.message)
        except OSError as exc:
            log.error("falha ao gravar a mensagem no inbox (%s)", type(exc).__name__)


async def poll_loop(
    reader: CouponReader,
    store: MessageStore,
    interval: float = POLL_SECONDS,
    timeout: float = POLL_TIMEOUT_SECONDS,
) -> None:
    """Catch-up periódico; o heartbeat só é gravado quando o Telegram responde."""
    while True:
        await asyncio.sleep(interval)
        try:
            saved = await asyncio.wait_for(reader.catch_up(), timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - sem resposta: sem heartbeat, tenta de novo
            log.warning("catch-up falhou (%s); heartbeat não atualizado", describe(exc))
            continue
        if saved:
            log.info("%s mensagem(ns) recuperada(s) no catch-up", saved)
        try:
            store.heartbeat()
        except OSError as exc:
            log.error("falha ao gravar o heartbeat (%s)", type(exc).__name__)


async def run_session(
    client: Any,
    channel_id: int,
    store: MessageStore,
    new_message_event: Any,
    *,
    backfill: int = 30,
    poll_seconds: float = POLL_SECONDS,
) -> None:
    """Uma conexão: autoriza, acha o canal, registra o handler, lê o atraso e escuta até cair."""
    await client.connect()
    if not await client.is_user_authorized():
        raise SessionInvalid
    await resolve_channel(client, channel_id)
    reader = CouponReader(client, channel_id, store, backfill)
    # Handler antes do backfill: nada que chegue no meio se perde (o id repetido é ignorado).
    client.add_event_handler(reader.on_new_message, new_message_event)
    # Sessão nova: as últimas N, ou só as posteriores ao último id gravado.
    saved = await (reader.catch_up() if store.last_id() else reader.backfill())
    log.info("conectado; %s mensagem(ns) nova(s) ao conectar", saved)
    store.heartbeat()
    poll = asyncio.create_task(poll_loop(reader, store, poll_seconds))
    try:
        await client.run_until_disconnected()
    finally:
        poll.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await poll


async def serve(
    make_client: Callable[[], Any],
    make_event: Callable[[], Any],
    channel_id: int,
    store: MessageStore,
    *,
    backfill: int = 30,
    poll_seconds: float = POLL_SECONDS,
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
        pause = delay
        try:
            await run_session(client, channel_id, store, make_event(),
                              backfill=backfill, poll_seconds=poll_seconds)
            delay = pause = RETRY_MIN_SECONDS
            log.warning("desconectado do Telegram; reconectando em %ss", pause)
        except SessionInvalid:
            raise
        except Exception as exc:  # noqa: BLE001 - rede/Telegram: tenta de novo
            pause = max(delay, wait_seconds(exc))
            log.error("falha na conexão (%s); nova tentativa em %ss", describe(exc), pause)
        finally:
            with contextlib.suppress(Exception):
                await client.disconnect()
        await sleep(pause)
        delay = min(delay * 2, RETRY_MAX_SECONDS)
