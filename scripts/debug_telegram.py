"""Diagnóstico do bot do Telegram e descoberta dos chat_id dos canais.

Uso:
    python scripts/debug_telegram.py           # valida o token e lista chats vistos pelo bot
    python scripts/debug_telegram.py --test    # envia "teste" para cada canal de TELEGRAM_CHANNELS

Para um canal aparecer na lista: adicione o bot como administrador do canal
e publique qualquer mensagem nele; depois rode este script.
O token nunca é impresso.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="envia mensagem de teste aos canais configurados")
    args = parser.parse_args()

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        print("TELEGRAM_BOT_TOKEN ausente no .env", file=sys.stderr)
        return 1
    base = f"https://api.telegram.org/bot{token}"

    async with httpx.AsyncClient(timeout=20) as client:
        me = (await client.get(f"{base}/getMe")).json()
        if not me.get("ok"):
            print(f"Token inválido: {me.get('description')}")
            return 1
        print(f"Bot: @{me['result'].get('username')} (id {me['result']['id']})")

        updates = (await client.get(f"{base}/getUpdates")).json().get("result", [])
        chats: dict[int, str] = {}
        for upd in updates:
            for key in ("message", "channel_post", "my_chat_member", "edited_channel_post"):
                chat = (upd.get(key) or {}).get("chat")
                if chat:
                    chats[chat["id"]] = f"{chat.get('type')}: {chat.get('title') or chat.get('username') or ''}"
        print("\nChats vistos pelo bot (use o id em TELEGRAM_CHANNELS):")
        for chat_id, desc in chats.items() or [("", "(nenhum; publique algo no canal e rode de novo)")]:
            print(f"  {chat_id}  {desc}")

        raw = os.environ.get("TELEGRAM_CHANNELS") or "{}"
        try:
            channels = json.loads(raw)
        except json.JSONDecodeError as exc:
            print(f"\nTELEGRAM_CHANNELS inválido no .env ({exc.msg}); corrija com os ids acima.")
            return 0
        print(f"\nTELEGRAM_CHANNELS configurado: {channels or '(vazio)'}")
        if args.test:
            for niche, chat_id in channels.items():
                r = (await client.post(f"{base}/sendMessage", json={
                    "chat_id": chat_id, "text": f"🤖 Teste do agente: canal do nicho '{niche}'",
                })).json()
                print(f"  {niche} → {chat_id}: {'ok' if r.get('ok') else r.get('description')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
