"""``python -m coupon_reader.login``: gera a TG_SESSION (rodar UMA vez, interativo).

Pede TG_API_ID, TG_API_HASH (de my.telegram.org), o telefone da conta
SECUNDÁRIA e o código que o Telegram manda; imprime a sessão em string.
Nada é gravado em disco.
"""
from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from getpass import getpass
from typing import Any

WARNING = (
    "ATENÇÃO: a linha abaixo é um SEGREDO. Quem tiver esta string entra na conta\n"
    "do Telegram sem senha nem código. Coloque-a só em TG_SESSION no .env do\n"
    "servidor, nunca em commit, chat ou print, e limpe a tela depois de copiar.\n"
    "Para invalidar: Telegram > Configurações > Dispositivos > encerrar a sessão."
)


async def login(client: Any, ask: Callable[[str], str], ask_secret: Callable[[str], str]) -> str:
    """Faz o login interativo e devolve a sessão em string."""
    await client.start(
        phone=lambda: ask("Telefone da conta secundária (com DDI, ex.: +5511999999999): "),
        code_callback=lambda: ask("Código que o Telegram enviou: "),
        password=lambda: ask_secret("Senha de duas etapas (se a conta tiver): "),
    )
    try:
        return client.session.save()
    finally:
        await client.disconnect()


def main() -> int:
    from telethon import TelegramClient
    from telethon.sessions import StringSession

    print("Login do coupon_reader: use a conta SECUNDÁRIA (docs/CUPONS.md).")
    try:
        api_id = int(input("TG_API_ID: ").strip())
    except ValueError:
        print("TG_API_ID deve ser um número.", file=sys.stderr)
        return 2
    api_hash = getpass("TG_API_HASH (não aparece na tela): ").strip()
    if not api_hash:
        print("TG_API_HASH vazio.", file=sys.stderr)
        return 2
    client = TelegramClient(StringSession(), api_id, api_hash)
    session = asyncio.run(login(client, input, getpass))
    print()
    print("=" * 72)
    print(WARNING)
    print("=" * 72)
    print(session)
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
