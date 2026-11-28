"""Job de métricas com conversionReport mockado, incluindo status da comissão."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from core.metrics import (
    CANCELLED,
    COMPLETED,
    PENDING,
    MetricsJob,
    _summarize,
    normalize_status,
    post_id_from_utm,
)
from models.db import AffiliateConversion, ProductPerformance, ScheduledPost
from services.shopee import CONVERSION_FIELDS, ShopeeService


def _order(status, qty=1, item_commission="1.00", oid="o"):
    return {"orderId": oid, "orderStatus": status, "items": [{"qty": qty, "itemTotalCommission": item_commission}]}


def _conv(cid, utm, commission, *, status="COMPLETED", orders=None):
    """Conversão no formato do conversionReport (valores como strings, igual à API)."""
    if orders is None:
        orders = [_order(status, oid=f"{cid}-o0")]
    return {
        "conversionId": int(cid.lstrip("c")) if cid.lstrip("c").isdigit() else cid,
        "purchaseTime": 1764000000,
        "utmContent": utm,
        "netCommission": str(commission),
        "conversionStatus": status,
        "orders": orders,
    }


def _shopee(pages):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "conversionReport" in body["query"]
        page = pages[calls["n"]]
        calls["n"] += 1
        return httpx.Response(200, json={"data": {"conversionReport": page}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ShopeeService(app_id="a", secret="s", http_client=http), calls


async def _seed_posts():
    async with AsyncSession(engine) as s:
        for niche, channel in (("pet", "-100pet"), ("tecnologia", "-100tec")):
            s.add(ScheduledPost(
                product_name=f"Produto {niche}", niche=niche, channel_id=channel,
                affiliate_link=f"https://s.shopee.com.br/{niche}", status="published",
                scheduled_time=datetime.now(UTC), posted_at=datetime.now(UTC),
            ))
        await s.commit()
        return [p.id for p in (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars()]


async def _perf():
    async with AsyncSession(engine) as s:
        rows = (await s.execute(select(ProductPerformance).order_by(ProductPerformance.post_id))).scalars().all()
        return [
            (r.post_id, r.niche, r.channel_id, r.orders, r.items_sold, r.commission_earned, r.commission_pending)
            for r in rows
        ]


def _page(*nodes, more=False, scroll=None):
    return {"nodes": list(nodes), "pageInfo": {"hasNextPage": more, "scrollId": scroll}}


# --- consulta ---

def test_consulta_pede_os_campos_de_status():
    assert "conversionStatus" in CONVERSION_FIELDS
    assert "orderStatus" in CONVERSION_FIELDS
    assert "itemTotalCommission" in CONVERSION_FIELDS


# --- normalização e resumo por status ---

@pytest.mark.parametrize(
    ("raw", "esperado"),
    [
        ("COMPLETED", COMPLETED), ("completed", COMPLETED), (" Completed ", COMPLETED),
        ("PENDING", PENDING), ("UNPAID", PENDING),
        ("CANCELLED", CANCELLED), ("CANCELED", CANCELLED),
        (None, None), ("", None), ("ALL", None), ("QUALQUER_COISA", None),
    ],
)
def test_normalize_status(raw, esperado):
    assert normalize_status(raw) == esperado


def test_resumo_concluida():
    s = _summarize(_conv("c1", "tg-pet-p1", 2.5, status="COMPLETED"))
    assert s.commission == {PENDING: 0.0, COMPLETED: 2.5, CANCELLED: 0.0}
    assert (s.orders, s.items, s.unknown_status) == (1, 1, 0)


def test_resumo_pendente_e_unpaid():
    for status in ("PENDING", "UNPAID"):
        s = _summarize(_conv("c1", "u", 2.0, status=status))
        assert s.commission[PENDING] == 2.0 and s.commission[COMPLETED] == 0.0
        assert s.orders == 1


def test_resumo_cancelada_nao_conta_pedido_nem_item():
    s = _summarize(_conv("c1", "u", 4.0, status="CANCELLED"))
    assert s.commission == {PENDING: 0.0, COMPLETED: 0.0, CANCELLED: 4.0}
    assert (s.orders, s.items, s.net) == (0, 0, 0.0)


def test_resumo_mistura_pedidos_divide_pela_comissao_dos_itens():
    node = _conv("c1", "u", 10.0, status="PENDING", orders=[
        _order("COMPLETED", qty=2, item_commission="3.00", oid="a"),
        _order("CANCELLED", qty=1, item_commission="1.00", oid="b"),
        _order("PENDING", qty=1, item_commission="1.00", oid="c"),
    ])
    s = _summarize(node)
    assert s.commission == {COMPLETED: 6.0, CANCELLED: 2.0, PENDING: 2.0}
    assert (s.orders, s.items) == (2, 3)


def test_resumo_status_do_pedido_nulo_usa_o_da_conversao():
    node = _conv("c1", "u", 3.0, status="COMPLETED", orders=[_order(None)])
    s = _summarize(node)
    assert s.commission[COMPLETED] == 3.0 and s.unknown_status == 0


def test_resumo_sem_status_algum_conta_como_pendente():
    node = _conv("c1", "u", 3.0, status=None, orders=[_order(None)])
    s = _summarize(node)
    assert s.commission[PENDING] == 3.0 and s.commission[COMPLETED] == 0.0
    assert s.unknown_status == 1


def test_resumo_sem_comissao_nos_itens_divide_igualmente():
    node = _conv("c1", "u", 4.0, orders=[
        _order("COMPLETED", item_commission="0", oid="a"),
        _order("CANCELLED", item_commission="0", oid="b"),
    ])
    s = _summarize(node)
    assert s.commission[COMPLETED] == 2.0 and s.commission[CANCELLED] == 2.0


def test_resumo_conversao_sem_pedidos_usa_status_da_conversao():
    node = {"conversionId": 1, "netCommission": "1.5", "conversionStatus": "CANCELLED", "orders": []}
    assert _summarize(node).commission[CANCELLED] == 1.5


# --- job completo ---

def test_post_id_from_utm():
    assert post_id_from_utm("tg-pet-p42") == 42
    assert post_id_from_utm("p7") == 7
    assert post_id_from_utm("tg-pet") is None
    assert post_id_from_utm("") is None
    assert post_id_from_utm(None) is None
    assert post_id_from_utm("tg-pet-px") is None


def test_job_separa_concluida_pendente_e_ignora_cancelada(fresh_db):
    pet, tec = asyncio.run(_seed_posts())
    pages = [
        _page(
            _conv("c1", f"tg-pet-p{pet}", 2.5, status="COMPLETED"),
            _conv("c2", f"tg-pet-p{pet}", 1.0, status="PENDING"),
            _conv("c3", "outra-campanha", 99.0),
            more=True, scroll="s1",
        ),
        _page(
            _conv("c4", f"tg-pet-p{pet}", 5.0, status="CANCELLED"),
            _conv("c5", f"tg-tecnologia-p{tec}", 1.25, status="COMPLETED"),
        ),
    ]
    shopee, calls = _shopee(pages)
    attributed = asyncio.run(MetricsJob(shopee).run_once(days=7))

    assert calls["n"] == 2
    assert attributed == 4
    # (post, nicho, canal, pedidos, itens, concluída, pendente)
    assert asyncio.run(_perf()) == [
        (pet, "pet", "-100pet", 2, 2, 2.5, 1.0),
        (tec, "tecnologia", "-100tec", 1, 1, 1.25, 0.0),
    ]


def test_job_grava_status_e_comissoes_da_conversao(fresh_db):
    pet, _ = asyncio.run(_seed_posts())
    shopee, _ = _shopee([_page(_conv("c7", f"tg-pet-p{pet}", 4.0, status="CANCELLED"))])
    asyncio.run(MetricsJob(shopee).run_once())

    async def get():
        async with AsyncSession(engine) as s:
            return await s.get(AffiliateConversion, "7")

    row = asyncio.run(get())
    assert row.status == "CANCELLED"
    assert (row.net_commission, row.commission_cancelled, row.orders) == (0.0, 4.0, 0)


def test_pendente_que_vira_concluida_e_depois_cancelada(fresh_db):
    pet, _ = asyncio.run(_seed_posts())
    for status, esperado in (
        ("PENDING", (pet, "pet", "-100pet", 1, 1, 0.0, 2.0)),
        ("COMPLETED", (pet, "pet", "-100pet", 1, 1, 2.0, 0.0)),
        ("CANCELLED", (pet, "pet", "-100pet", 0, 0, 0.0, 0.0)),
    ):
        shopee, _ = _shopee([_page(_conv("c1", f"tg-pet-p{pet}", 2.0, status=status))])
        asyncio.run(MetricsJob(shopee).run_once())
        assert asyncio.run(_perf()) == [esperado], status


def test_job_idempotente(fresh_db):
    pet, _ = asyncio.run(_seed_posts())
    page = _page(_conv("c1", f"tg-pet-p{pet}", 2.0))
    shopee, _ = _shopee([page, page])
    job = MetricsJob(shopee)
    asyncio.run(job.run_once())
    asyncio.run(job.run_once())
    assert asyncio.run(_perf()) == [(pet, "pet", "-100pet", 1, 1, 2.0, 0.0)]


def test_conversao_de_post_inexistente_nao_quebra(fresh_db):
    shopee, _ = _shopee([_page(_conv("c9", "tg-pet-p999", 1.0))])
    assert asyncio.run(MetricsJob(shopee).run_once()) == 1
    assert asyncio.run(_perf()) == []

    async def conv():
        async with AsyncSession(engine) as s:
            return (await s.get(AffiliateConversion, "9")).post_id

    assert asyncio.run(conv()) == 999
