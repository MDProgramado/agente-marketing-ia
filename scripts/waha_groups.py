"""Lista id e nome dos grupos do WhatsApp da conta logada no WAHA.

Serve para montar o WHATSAPP_GROUPS do .env (docs/WHATSAPP.md). Só lê.

Uso:
    docker compose exec agent python scripts/waha_groups.py

A chave da API (WAHA_API_KEY) nunca é impressa.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import settings  # noqa: E402
from services.waha import WahaClient, WahaError  # noqa: E402


async def main(client: WahaClient | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if client is None:
        if not settings.waha_api_key:
            print("WAHA_API_KEY ausente no .env", file=sys.stderr)
            return 1
        client = WahaClient(settings.waha_url, settings.waha_api_key, settings.waha_session)
    try:
        status = await client.session_status()
        print(f"Sessão {client.session}: {status}")
        if status != "WORKING":
            print("Faça o login pelo painel do WAHA (docs/WHATSAPP.md) e rode de novo.", file=sys.stderr)
            return 1
        groups = await client.list_groups()
    except WahaError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    finally:
        await client.aclose()
    if not groups:
        print("Nenhum grupo nesta conta: crie os grupos (ou entre neles) e rode de novo.")
        return 0
    print("\nGrupos:")
    for group_id, name in groups:
        print(f"  {group_id}  {name}")
    model = json.dumps({"grupo_pet": groups[0][0]}, ensure_ascii=False)
    print(f"\nNo .env, use o grupo de destino de cada um (grupo_mulher, grupo_pet... ver docs/GRUPOS.md):"
          f"\nWHATSAPP_GROUPS={model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
