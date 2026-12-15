"""Etapa 4: watchlist diária de preços (sem rede; adapters falsos)."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.watchlist as wl
from config.settings import engine
from core.health import marketplace_errors
from core.watchlist import WatchlistJob
from models.db import PriceHistory, ScheduledPost
from models.offer import Offer
from services.marketplaces.base import MarketplaceAdapter, MarketplaceError
from services.marketplaces.shopee import ShopeeAdapter
from services.price_history import record_observations
from services.shopee import ShopeeService

# 06:00 UTC = 03:00 em São Paulo (horário padrão da watchlist).
NIGHT = datetime(2026, 11, 28, 6, 0, tzinfo=UTC)


def run(coro):
    return asyncio.run(coro)


def offer(item_id, price, source="shopee", **kw):
    base = dict(title=f"Fone bluetooth {item_id}", image="https://cdn/x.jpg",
                link_product=f"https://shopee.com.br/product/1/{item_id}", sales=20000, rating=4.9,
                discount_pct=50, commission=5.0)
    return Offer(source=source, item_id=item_id, price_now=price, **{**base, **kw})


class FakeAdapter(MarketplaceAdapter):
    def __init__(self, source, prices, fail=False):
        self.source = source
        self.prices = prices
        self.fail = fail
        self.asked: list[list[str]] = []

    async def search_offers(self, keyword, limit=20):
        return []

    async def get_offer(self, item_id, shop_id=None):
        raise NotImplementedError

    async def make_affiliate_link(self, o, sub_ids):
        return f"https://s.shopee.com.br/{o.item_id}"

    async def get_offers_by_ids(self, ids):
        self.asked.append(list(ids))
        if self.fail:
            raise MarketplaceError("fora do ar", code="500")
        return [offer(i, self.prices[i], source=self.source) for i in ids if i in self.prices]


class NoWatchAdapter(FakeAdapter):
    async def get_offers_by_ids(self, ids):
        raise NotImplementedError


def _history(item_id, price=100.0, source="shopee", days=(15, 13, 11, 9, 7, 5), niche="tecnologia"):
    for d in days:
        run(record_observations([offer(item_id, price, source=source)], niche=niche, now=NIGHT - timedelta(days=d)))


def _agent(*adapters):
    from core.agent import MarketingAgent
    from tests.test_agent_dry_run import FakeCaption

    agent = MarketingAgent.__new__(MarketingAgent)
    agent.marketplace = adapters[0]
    agent.extra_adapters = {a.source: a for a in adapters[1:]}
    agent.caption = FakeCaption()
    return agent


async def _posts():
    async with AsyncSession(engine) as s:
        return (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars().all()


def test_posta_so_queda_real_e_grava_observacoes(fresh_db):
    _history("1")  # vai cair para 70: queda real
    _history("2")  # continua a 100: sem queda
    shopee = FakeAdapter("shopee", {"1": 70.0, "2": 100.0})
    result = run(WatchlistJob(_agent(shopee)).run_once(now=NIGHT))
    assert result.posted == 1
    (post,) = run(_posts())
    assert (post.item_id, post.niche, post.status) == ("1", "grupo_tecnologia", "pending")
    assert "PROMOÇÃO" in post.caption

    async def today_obs():
        async with AsyncSession(engine) as s:
            return {r.product_id: r.price for r in (await s.execute(
                select(PriceHistory).where(PriceHistory.day == "2026-11-28"))).scalars()}

    assert run(today_obs()) == {"1": 70.0, "2": 100.0}


def test_respeita_max_posts_per_cycle(fresh_db, monkeypatch):
    monkeypatch.setattr(wl.settings, "max_posts_per_cycle", 1)
    for i in ("1", "2", "3"):
        _history(i)
    shopee = FakeAdapter("shopee", {"1": 60.0, "2": 60.0, "3": 60.0})
    assert run(WatchlistJob(_agent(shopee)).run_once(now=NIGHT)).posted == 1


def test_respeita_cooldown(fresh_db):
    from models.db import SentProduct

    _history("1")

    async def sent():
        async with AsyncSession(engine) as s:
            s.add(SentProduct(item_id="1", product_name="x", last_sent_at=NIGHT - timedelta(days=2),
                              last_sent_price=75.0, sent_at=NIGHT - timedelta(days=2)))
            await s.commit()

    run(sent())
    shopee = FakeAdapter("shopee", {"1": 70.0})  # queda real, mas só ~7% abaixo do último envio
    assert run(WatchlistJob(_agent(shopee)).run_once(now=NIGHT)).posted == 0


def test_fonte_sem_get_offers_by_ids_e_pulada(fresh_db):
    _history("1", source="mercadolivre")
    _history("2")
    ml = NoWatchAdapter("mercadolivre", {})
    shopee = FakeAdapter("shopee", {"2": 60.0})
    result = run(WatchlistJob(_agent(shopee, ml)).run_once(now=NIGHT))
    assert "mercadolivre" in result.skipped_sources
    assert result.posted == 1


def test_erro_numa_fonte_nao_impede_as_outras(fresh_db, monkeypatch):
    monkeypatch.setattr(wl, "RETRY_WAIT", 0)
    _history("1", source="mercadolivre")
    _history("2")
    ml = FakeAdapter("mercadolivre", {}, fail=True)
    shopee = FakeAdapter("shopee", {"2": 60.0})
    result = run(WatchlistJob(_agent(shopee, ml)).run_once(now=NIGHT))
    assert result.failed_sources == ["mercadolivre"]
    assert len(ml.asked) == 3  # retry
    assert result.posted == 1
    assert run(marketplace_errors("mercadolivre"))[0] == 1


def test_fonte_sem_adapter_configurado_e_pulada(fresh_db):
    _history("1", source="amazon")
    result = run(WatchlistJob(_agent(FakeAdapter("shopee", {}))).run_once(now=NIGHT))
    assert "amazon" in result.skipped_sources


def test_seleciona_itens_observados_ha_mais_tempo_primeiro(fresh_db, monkeypatch):
    monkeypatch.setattr(wl.settings, "watchlist_max_items_per_run", 2)
    _history("poucas", days=(2,))
    _history("muitas", days=(10, 9, 8, 7, 6))
    _history("antiga", days=(25, 24))
    _history("fora", days=(40,))  # fora de WATCHLIST_DAYS (30)
    shopee = FakeAdapter("shopee", {})
    run(WatchlistJob(_agent(shopee)).run_once(now=NIGHT))
    assert shopee.asked == [["antiga", "muitas"]]


def test_rodizio_itens_consultados_vao_para_o_fim_da_fila(fresh_db, monkeypatch):
    monkeypatch.setattr(wl.settings, "watchlist_max_items_per_run", 1)
    _history("a", days=(9,))
    _history("b", days=(8,))
    shopee = FakeAdapter("shopee", {"a": 100.0, "b": 100.0})
    job = WatchlistJob(_agent(shopee))
    run(job.run_once(now=NIGHT))
    run(job.run_once(now=NIGHT + timedelta(days=1)))
    assert shopee.asked == [["a"], ["b"]]


def test_retencao_apaga_observacoes_antigas(fresh_db):
    _history("1", days=(100, 91, 89, 5))
    run(WatchlistJob(_agent(FakeAdapter("shopee", {}))).run_once(now=NIGHT))

    async def days():
        async with AsyncSession(engine) as s:
            return sorted(r.day for r in (await s.execute(select(PriceHistory))).scalars())

    assert all(d >= "2026-08-30" for d in run(days()))  # 90 dias antes de 28/11
    assert len(run(days())) == 2


def test_roda_uma_vez_por_dia_no_horario(fresh_db):
    job = WatchlistJob(_agent(FakeAdapter("shopee", {})))
    assert run(job.due(NIGHT)) is True
    run(job.run_if_due(NIGHT))
    assert run(job.due(NIGHT + timedelta(minutes=30))) is False  # mesmo dia
    assert run(job.due(NIGHT + timedelta(hours=5))) is False  # outro horário
    assert run(job.due(NIGHT + timedelta(days=1))) is True


def test_shopee_get_offers_by_ids_consulta_por_item(monkeypatch):
    import services.marketplaces.shopee as shp

    monkeypatch.setattr(shp, "WATCHLIST_REQUEST_INTERVAL", 0)
    queries = []

    def handler(request):
        q = json.loads(request.content)["query"]
        queries.append(q)
        if "itemId: 404" in q:
            return httpx.Response(200, json={"data": {"productOfferV2": {"nodes": []}}})
        return httpx.Response(200, json={"data": {"productOfferV2": {"nodes": [
            {"itemId": 7, "productName": "X", "price": "10", "productLink": "https://shopee.com.br/p/7"}]}}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = ShopeeService(app_id="a", secret="s", http_client=http)
    try:
        offers = run(ShopeeAdapter(service).get_offers_by_ids(["7", "404"]))
    finally:
        run(service.aclose())
    assert [o.item_id for o in offers] == ["7"]
    assert any("productOfferV2(itemId: 7" in q for q in queries)
    assert run(ShopeeAdapter(service).get_offers_by_ids(["abc"])) == []


def test_shopee_get_offers_by_ids_isola_erro_de_um_item(monkeypatch):
    import services.marketplaces.shopee as shp
    from services.shopee import ShopeeAPIError

    monkeypatch.setattr(shp, "WATCHLIST_REQUEST_INTERVAL", 0)

    class Service:
        async def offer_by_item_id(self, item_id):
            if item_id == "1":
                raise ShopeeAPIError("item bloqueado", code="11001")
            return {"itemId": int(item_id), "productName": "X", "price": 10.0,
                    "productLink": f"https://shopee.com.br/p/{item_id}"}

    assert [o.item_id for o in run(ShopeeAdapter(Service()).get_offers_by_ids(["1", "2"]))] == ["2"]

    class Down(Service):
        async def offer_by_item_id(self, item_id):
            raise ShopeeAPIError("fora", code="11001")

    with pytest.raises(ShopeeAPIError):
        run(ShopeeAdapter(Down()).get_offers_by_ids(["1", "2"]))


def test_watchlist_pula_quase_duplicado_de_post_recente(fresh_db):
    async def recent_post():
        async with AsyncSession(engine) as s:
            s.add(ScheduledPost(product_name="Fone bluetooth X1 premium", niche="tecnologia", channel_id="-100tec",
                                source="shopee", item_id="999", image_url="", caption="", status="published",
                                scheduled_time=NIGHT - timedelta(days=1), created_at=NIGHT - timedelta(days=1)))
            await s.commit()

    run(recent_post())
    _history("X1", price=100.0)
    shopee = FakeAdapter("shopee", {"X1": 60.0})
    result = run(WatchlistJob(_agent(shopee)).run_once(now=NIGHT))
    assert result.posted == 0


def test_watchlist_sem_post_parecido_agenda_a_queda_real(fresh_db):
    """Controle do teste acima: o mesmo cenário sem o post parecido agenda."""
    _history("X1", price=100.0)
    result = run(WatchlistJob(_agent(FakeAdapter("shopee", {"X1": 60.0}))).run_once(now=NIGHT))
    assert result.posted == 1
