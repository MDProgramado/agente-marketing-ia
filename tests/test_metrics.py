"""Job de métricas com conversionReport mockado."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import httpx
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from core.metrics import MetricsJob, post_id_from_utm
from models.db import AffiliateConversion, ProductPerformance, ScheduledPost
from services.shopee import ShopeeService


def _conv(cid, utm, commission, orders=1, qty=1):
    return {
        "conversionId": cid,
        "purchaseTime": 1764000000,
        "utmContent": utm,
        "netCommission": str(commission),
        "orders": [
            {"orderId": f"{cid}-o{i}", "items": [{"itemId": 1, "qty": qty, "itemTotalCommission": "1"}]}
            for i in range(orders)
        ],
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
                scheduled_time=datetime.now(timezone.utc), posted_at=datetime.now(timezone.utc),
            ))
        await s.commit()
        return [p.id for p in (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars()]


async def _perf():
    async with AsyncSession(engine) as s:
        rows = (await s.execute(select(ProductPerformance).order_by(ProductPerformance.post_id))).scalars().all()
        return [(r.post_id, r.niche, r.channel_id, r.orders, r.items_sold, r.commission_earned) for r in rows]


def test_post_id_from_utm():
    assert post_id_from_utm("tg-pet-p42") == 42
    assert post_id_from_utm("p7") == 7
    assert post_id_from_utm("tg-pet") is None
    assert post_id_from_utm("") is None
    assert post_id_from_utm(None) is None
    assert post_id_from_utm("tg-pet-px") is None


def test_metricas_atribui_por_post_e_ignora_sub_id_desconhecido(fresh_db):
    pet, tec = asyncio.run(_seed_posts())
    pages = [
        {"nodes": [_conv("c1", f"tg-pet-p{pet}", 2.5, orders=2, qty=3),
                   _conv("c2", "outra-campanha", 99.0)],
         "pageInfo": {"hasNextPage": True, "scrollId": "s1"}},
        {"nodes": [_conv("c3", f"tg-tecnologia-p{tec}", 1.25),
                   _conv("c4", f"tg-pet-p{pet}", 0.75)],
         "pageInfo": {"hasNextPage": False}},
    ]
    shopee, calls = _shopee(pages)
    attributed = asyncio.run(MetricsJob(shopee).run_once(days=7))

    assert calls["n"] == 2
    assert attributed == 3
    assert asyncio.run(_perf()) == [
        (pet, "pet", "-100pet", 3, 7, 3.25),
        (tec, "tecnologia", "-100tec", 1, 1, 1.25),
    ]


def test_metricas_idempotente_e_atualiza_comissao(fresh_db):
    pet, _ = asyncio.run(_seed_posts())
    page = {"nodes": [_conv("c1", f"tg-pet-p{pet}", 2.0)], "pageInfo": {"hasNextPage": False}}
    shopee, _ = _shopee([page, page])
    job = MetricsJob(shopee)
    asyncio.run(job.run_once())
    asyncio.run(job.run_once())
    assert asyncio.run(_perf()) == [(pet, "pet", "-100pet", 1, 1, 2.0)]

    # Comissão revisada pela Shopee (ex.: devolução): o total acompanha.
    changed = {"nodes": [_conv("c1", f"tg-pet-p{pet}", 0.5)], "pageInfo": {"hasNextPage": False}}
    shopee2, _ = _shopee([changed])
    asyncio.run(MetricsJob(shopee2).run_once())
    assert asyncio.run(_perf()) == [(pet, "pet", "-100pet", 1, 1, 0.5)]


def test_conversao_de_post_inexistente_nao_quebra(fresh_db):
    page = {"nodes": [_conv("c9", "tg-pet-p999", 1.0)], "pageInfo": {"hasNextPage": False}}
    shopee, _ = _shopee([page])
    assert asyncio.run(MetricsJob(shopee).run_once()) == 1
    assert asyncio.run(_perf()) == []

    async def conv():
        async with AsyncSession(engine) as s:
            return (await s.get(AffiliateConversion, "c9")).post_id

    assert asyncio.run(conv()) == 999
