"""Smoke test da Shopee Affiliate Open API (usa credenciais reais do .env).

Uso:
    python scripts/smoke_shopee.py                 # diagnóstico: busca, link curto e relatório
    python scripts/smoke_shopee.py URL_DO_PRODUTO  # só gera link curto para esse produto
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

from services.shopee import _OFFER_FIELDS, ShopeeAPIError, ShopeeService  # noqa: E402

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
        if type_name in seen or depth > 4 or type_name.startswith("__"):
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


_SEARCH = (
    "query S($keyword: String, $limit: Int{extra_vars}) {{ productOfferV2(keyword: $keyword, "
    "limit: $limit{extra_args}) {{ nodes {{ {fields} }} pageInfo {{ hasNextPage }} }} }}"
)
_ESSENCIAIS = "itemId shopId productName price"
_SEM_LINKS = _OFFER_FIELDS.replace("productLink", "").replace("offerLink", "")


async def _try(service: ShopeeService, label: str, coro) -> object | None:
    try:
        result = await coro
    except ShopeeAPIError as exc:
        print(f"  [FALHOU] {label}: {exc} (code={exc.code})")
        return None
    except Exception as exc:  # noqa: BLE001
        print(f"  [FALHOU] {label}: {type(exc).__name__}: {exc}")
        return None
    print(f"  [OK]     {label}")
    return result


def _search(service: ShopeeService, keyword: str, fields: str, limit: int = 10, sort: int | None = None):
    extra_vars = ", $sortType: Int" if sort is not None else ""
    extra_args = ", sortType: $sortType" if sort is not None else ""
    query = _SEARCH.format(fields=" ".join(fields.split()), extra_vars=extra_vars, extra_args=extra_args)
    variables = {"keyword": keyword, "limit": limit}
    if sort is not None:
        variables["sortType"] = sort
    return service._execute(query, variables)


def _count(data) -> str:
    nodes = ((data or {}).get("productOfferV2") or {}).get("nodes") or []
    return f"{len(nodes)} produto(s)"


async def diagnose(service: ShopeeService) -> int:
    """Testa variações para isolar o que a API aceita. Não posta nada."""
    print("1) Busca de produtos (productOfferV2)")
    variants = [
        ("keyword ASCII 'fone', campos essenciais", ("fone", _ESSENCIAIS, 10, None)),
        ("keyword ASCII 'fone', todos os campos", ("fone", _OFFER_FIELDS, 10, None)),
        ("keyword ASCII 'fone', sem productLink/offerLink", ("fone", _SEM_LINKS, 10, None)),
        ("keyword ASCII 'fone', limit 20", ("fone", _ESSENCIAIS, 20, None)),
        ("keyword ASCII 'fone', sortType 2", ("fone", _ESSENCIAIS, 10, 2)),
        ("keyword com acento 'aspirador de pó vertical'", ("aspirador de pó vertical", _ESSENCIAIS, 10, None)),
        ("keyword com espaços sem acento 'aspirador vertical'", ("aspirador vertical", _ESSENCIAIS, 10, None)),
    ]
    for label, (kw, fields, limit, sort) in variants:
        data = await _try(service, label, _search(service, kw, fields, limit, sort))
        if data is not None:
            print(f"           -> {_count(data)}")

    print("\n2) search_products('fone') como o agente usa (mais vendidos, com retry)")
    nodes = await _try(service, "search_products", service.search_products("fone")) or []
    link_origem = None
    primeiro = None
    for node in nodes[:5]:
        print(
            f"           {node.get('productName', '')[:50]!r} | R$ {node.get('price')} | "
            f"desc {node.get('discount')}% | nota {node.get('ratingStar')} | vendas {node.get('sales')}"
        )
        link_origem = link_origem or node.get("productLink")
        primeiro = primeiro or node

    if primeiro and primeiro.get("shopId") and primeiro.get("itemId"):
        print("\n2b) product_offer(shopId, itemId)")
        oferta = await _try(
            service, "product_offer", service.product_offer(primeiro["shopId"], primeiro["itemId"])
        )
        if oferta:
            print(f"           -> {oferta.get('productName', '')[:50]!r} R$ {oferta.get('price')}")

    print("\n3) Link curto (generateShortLink)")
    origem = link_origem or PRODUTO_EXEMPLO
    print(f"           origem: {origem}")
    link = await _try(service, "generate_short_link", service.generate_short_link(origem, ["smoke"]))
    if link:
        print(f"           -> {link}")

    print("\n4) Relatório de conversões (conversionReport, 7 dias)")
    import time

    now = int(time.time())
    minimo = "{ conversionReport(purchaseTimeStart: %d, purchaseTimeEnd: %d, limit: 10) { nodes { conversionId } } }"
    await _try(service, "consulta mínima, literais", service._execute("query " + minimo % (now - 7 * 86400, now)))
    await _try(
        service,
        "consulta mínima, variáveis Int64",
        service._execute(
            "query R($s: Int64, $e: Int64) { conversionReport(purchaseTimeStart: $s, purchaseTimeEnd: $e,"
            " limit: 10) { nodes { conversionId } } }",
            {"s": now - 7 * 86400, "e": now},
        ),
    )
    janela = (now - 30 * 86400, now)
    por_campo = [
        "purchaseTime", "utmContent", "netCommission", "totalCommission", "conversionStatus",
        "orders { orderId }", "orders { orderStatus }", "orders { items { qty } }",
        "orders { items { itemId } }", "orders { items { itemTotalCommission } }",
    ]
    print("           campo a campo (30 dias):")
    for campo in por_campo:
        q = (
            f"query {{ conversionReport(purchaseTimeStart: {janela[0]}, purchaseTimeEnd: {janela[1]},"
            f" limit: 50) {{ nodes {{ conversionId {campo} }} }} }}"
        )
        await _try(service, f"  {campo}", service._execute(q))
    conv = await _try(service, "conversion_report (como o agente usa)", service.conversion_report(7))
    if conv is not None:
        variante = service._page_info_variant or "(nenhuma)"
        print(f"           -> {len(conv)} conversão(ões); paginação aceita: {variante!r}")
        for node in conv[:3]:
            print(f"           utmContent={node.get('utmContent')!r} netCommission={node.get('netCommission')}")
    return await diagnose_status(service)


# Campos de status do conversionReport (nomes da introspecção autenticada).
STATUS_FIELDS = {
    "conversionStatus": ("conversionStatus", lambda n: [n.get("conversionStatus")]),
    "orders.orderStatus": (
        "orders { orderStatus }",
        lambda n: [o.get("orderStatus") for o in n.get("orders") or []],
    ),
    "orders.items.displayItemStatus": (
        "orders { items { displayItemStatus } }",
        lambda n: [i.get("displayItemStatus") for o in n.get("orders") or [] for i in o.get("items") or []],
    ),
    "orders.items.fraudStatus": (
        "orders { items { fraudStatus } }",
        lambda n: [i.get("fraudStatus") for o in n.get("orders") or [] for i in o.get("items") or []],
    ),
}


async def _enum_values(service: ShopeeService, name: str) -> list[str] | None:
    data = await service._execute(
        "query E($n: String!) { __type(name: $n) { kind enumValues { name } } }", {"n": name}
    )
    t = data.get("__type") or {}
    return [v["name"] for v in t.get("enumValues") or []] if t.get("kind") == "ENUM" else None


async def diagnose_status(service: ShopeeService, days: int = 89) -> int:
    """Testa cada campo de status isoladamente e conta valores preenchidos x nulos."""
    import time

    from services.shopee import CONVERSION_FIELDS

    now = int(time.time())
    start = now - days * 86400
    print(f"\n5) Campos de status do conversionReport ({days} dias)")
    for enum in ("DisplayOrderStatus", "ConversionStatus"):
        values = await _try(service, f"valores do enum {enum}", _enum_values(service, enum))
        if values is not None:
            print(f"           -> {values}")

    def query(fields: str, page_info: str = "") -> str:
        return (
            f"query {{ conversionReport(purchaseTimeStart: {start}, purchaseTimeEnd: {now}, limit: 100)"
            f" {{ nodes {{ conversionId {fields} }} {page_info} }} }}"
        )

    for label, (fields, extract) in STATUS_FIELDS.items():
        data = await _try(service, f"isolado: {label}", service._execute(query(fields)))
        if data is None:
            continue
        nodes = (data.get("conversionReport") or {}).get("nodes") or []
        values = [v for n in nodes for v in extract(n)]
        filled = [v for v in values if v not in (None, "")]
        print(
            f"           -> {len(nodes)} conversão(ões), {len(filled)} valor(es) preenchido(s), "
            f"{len(values) - len(filled)} nulo(s); distintos: {sorted(set(map(str, filled)))}"
        )
        if not nodes:
            print("              (sem conversões na janela: não dá para saber se o valor viria nulo)")

    combo = CONVERSION_FIELDS
    await _try(
        service,
        "combinação usada pelo agente + pageInfo",
        service._execute(query(combo, "pageInfo { hasNextPage scrollId }")),
    )
    return 0


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default=None)
    parser.add_argument("--introspect", action="store_true")
    parser.add_argument("--status", action="store_true", help="só o diagnóstico dos campos de status")
    args = parser.parse_args()

    async with ShopeeService() as service:
        if args.introspect:
            await introspect(service)
            return 0
        if args.status:
            return await diagnose_status(service)
        if args.url:
            print(await service.generate_short_link(args.url, sub_ids=["smoke"]))
            return 0
        return await diagnose(service)


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except Exception as exc:  # noqa: BLE001
        print(f"SMOKE FALHOU: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
