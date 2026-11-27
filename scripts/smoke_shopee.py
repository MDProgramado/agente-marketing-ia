"""Smoke test da Shopee Affiliate Open API (usa credenciais reais do .env).

Uso:
    python scripts/smoke_shopee.py                 # gera 1 link curto real e imprime
    python scripts/smoke_shopee.py URL_DO_PRODUTO  # idem, para um produto específico
    python scripts/smoke_shopee.py --introspect    # imprime os campos reais do schema

O ``--introspect`` serve para confirmar os nomes de campos que o cliente usa
(``priceDiscountRate``, ``productLink``, ``utmContent`` etc.) contra o schema
GraphQL real, já que eles não foram confirmados sem credenciais.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from services.shopee import ShopeeService  # noqa: E402

PRODUTO_EXEMPLO = "https://shopee.com.br/Produto-de-exemplo-i.123456789.987654321"
CAMPOS_DE_INTERESSE = ("productOfferV2", "conversionReport", "validatedReport", "generateShortLink")

_TYPE_REF = "kind name ofType { kind name ofType { kind name ofType { kind name } } }"
_ROOT_QUERY = (
    "query { __schema { queryType { name } mutationType { name } } }"
)
_TYPE_QUERY = (
    "query T($name: String!) { __type(name: $name) { name kind "
    "fields { name args { name type { " + _TYPE_REF + " } } type { " + _TYPE_REF + " } } "
    "inputFields { name type { " + _TYPE_REF + " } } } }"
)


def _type_name(ref: dict | None) -> str:
    if not ref:
        return "?"
    if ref.get("kind") == "NON_NULL":
        return _type_name(ref.get("ofType")) + "!"
    if ref.get("kind") == "LIST":
        return "[" + _type_name(ref.get("ofType")) + "]"
    return ref.get("name") or "?"


def _base_name(ref: dict | None) -> str | None:
    while ref and ref.get("ofType"):
        ref = ref["ofType"]
    return ref.get("name") if ref else None


async def introspect(service: ShopeeService) -> None:
    root = (await service._execute(_ROOT_QUERY))["__schema"]
    seen: set[str] = set()

    async def dump(type_name: str, depth: int) -> None:
        if type_name in seen or depth > 3 or type_name.startswith("__"):
            return
        seen.add(type_name)
        t = (await service._execute(_TYPE_QUERY, {"name": type_name})).get("__type")
        if not t or t.get("kind") not in ("OBJECT", "INPUT_OBJECT"):
            return
        print(f"\n{'  ' * depth}type {type_name}")
        for f in (t.get("fields") or []) + (t.get("inputFields") or []):
            args = ", ".join(f"{a['name']}: {_type_name(a['type'])}" for a in f.get("args") or [])
            print(f"{'  ' * depth}  {f['name']}({args}): {_type_name(f['type'])}")
        for f in (t.get("fields") or []) + (t.get("inputFields") or []):
            for ref in [f["type"], *[a["type"] for a in f.get("args") or []]]:
                child = _base_name(ref)
                if child:
                    await dump(child, depth + 1)

    for root_type in (root.get("queryType"), root.get("mutationType")):
        if not root_type:
            continue
        t = (await service._execute(_TYPE_QUERY, {"name": root_type["name"]}))["__type"]
        for f in t.get("fields") or []:
            if f["name"] not in CAMPOS_DE_INTERESSE:
                continue
            args = ", ".join(f"{a['name']}: {_type_name(a['type'])}" for a in f.get("args") or [])
            print(f"\n=== {root_type['name']}.{f['name']}({args}): {_type_name(f['type'])}")
            for ref in [f["type"], *[a["type"] for a in f.get("args") or []]]:
                child = _base_name(ref)
                if child:
                    await dump(child, 1)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default=PRODUTO_EXEMPLO)
    parser.add_argument("--introspect", action="store_true")
    args = parser.parse_args()

    async with ShopeeService() as service:
        if args.introspect:
            await introspect(service)
        else:
            print(await service.generate_short_link(args.url, sub_ids=["smoke"]))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except Exception as exc:  # noqa: BLE001
        print(f"SMOKE FALHOU: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
