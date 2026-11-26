"""Smoke test da Shopee Affiliate Open API.

Lê SHOPEE_API_APP_ID / SHOPEE_API_SECRET do .env e gera 1 link curto real.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from services.shopee import ShopeeService  # noqa: E402

PRODUTO_EXEMPLO = "https://shopee.com.br/Produto-de-exemplo-i.123456789.987654321"


async def main() -> int:
    async with ShopeeService() as service:
        link = await service.generate_short_link(PRODUTO_EXEMPLO, sub_ids=["smoke"])
    print(link)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except Exception as exc:  # noqa: BLE001
        print(f"SMOKE FALHOU: {exc}", file=sys.stderr)
        raise SystemExit(1)
