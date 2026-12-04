"""``python -m coupon_reader.list_channels``: id e título dos canais da conta.

Use para achar o COUPON_CHANNEL_ID (número negativo, começa com -100).
Só lê a lista de conversas; precisa de TG_API_ID, TG_API_HASH e TG_SESSION.
"""
from __future__ import annotations

import asyncio
import sys
from typing import Any

from coupon_reader.config import ConfigError, load_config


async def list_channels(client: Any) -> list[tuple[int, str]]:
    return [(d.id, d.title or d.name or "") async for d in client.iter_dialogs() if d.is_channel]


async def _run(cfg) -> int:
    from telethon import TelegramClient
    from telethon.sessions import StringSession

    client = TelegramClient(StringSession(cfg.session), cfg.api_id, cfg.api_hash)
    await client.connect()
    try:
        if not await client.is_user_authorized():
            print("Sessão inválida: rode python -m coupon_reader.login.", file=sys.stderr)
            return 3
        for channel_id, title in await list_channels(client):
            print(f"{channel_id}\t{title}")
        return 0
    finally:
        await client.disconnect()


def main() -> int:
    try:
        cfg = load_config(require_channel=False)
    except ConfigError as exc:
        print(f"Configuração inválida: {exc}", file=sys.stderr)
        return 2
    return asyncio.run(_run(cfg))


if __name__ == "__main__":
    sys.exit(main())
