"""``python -m coupon_reader``: escuta o canal de cupons e alimenta o inbox."""
from __future__ import annotations

import asyncio
import logging
import sys
import time

from coupon_reader.config import ConfigError, load_config
from coupon_reader.reader import SessionInvalid, serve
from coupon_reader.store import MessageStore

log = logging.getLogger("coupon_reader")

# Sessão inválida: espera antes de sair para o "restart: unless-stopped" não
# martelar o Telegram com logins recusados.
INVALID_SESSION_PAUSE_SECONDS = 600


def make_factories(cfg):
    from telethon import TelegramClient, events
    from telethon.sessions import StringSession

    def make_client():
        return TelegramClient(
            StringSession(cfg.session),
            cfg.api_id,
            cfg.api_hash,
            auto_reconnect=True,
            connection_retries=10,
            retry_delay=5,
        )

    def make_event():
        return events.NewMessage(chats=[cfg.channel_id])

    return make_client, make_event


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("telethon").setLevel(logging.WARNING)
    try:
        cfg = load_config(require_channel=True)
    except ConfigError as exc:
        log.error("configuração inválida: %s", exc)
        return 2
    store = MessageStore(cfg.base_dir)
    make_client, make_event = make_factories(cfg)
    log.info("lendo o canal %s; inbox em %s", cfg.channel_id, store.inbox)
    try:
        asyncio.run(serve(make_client, make_event, cfg.channel_id, store, backfill=cfg.backfill))
    except SessionInvalid:
        log.error("sessão do Telegram inválida ou encerrada: gere outra com "
                  "python -m coupon_reader.login (docs/CUPONS.md)")
        time.sleep(INVALID_SESSION_PAUSE_SECONDS)
        return 3
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
