"""Teste de fluxo dry-run do agente (não envia, não grava agenda, não chama LLM real)."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from core.agent import MarketingAgent
from services.shopee import ShopeeService
import core.agent as agent_mod


SHOPEE_PAYLOAD = {
    "data": {
        "productOfferV2": {
            "nodes": [
                {
                    "itemId": 1001,
                    "shopId": 2002,
                    "productName": "Fone de Ouvido Bluetooth",
                    "price": "49.90",
                    "priceDiscountRate": 100,
                    "commission": "50.0",
                    "sales": 10000,
                    "ratingStar": "5",
                    "imageUrl": "https://cdn/img.jpg",
                    "productLink": "https://shopee.com.br/product/2002/1001",
                    "offerLink": "https://s.shopee.com.br/abc",
                }
            ]
        }
    }
}


def _mock_transport(payload):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)
    return httpx.MockTransport(handler)


def test_dry_run_imprime_e_nao_envia(monkeypatch):
    captured = {}

    async def fake_capture_price(product_id, price):
        captured["product_id"] = product_id
        captured["price"] = price

    async def fake_get_recent_prices(product_id, days=None):
        return [100.0, 200.0]

    monkeypatch.setattr(agent_mod, "capture_price", fake_capture_price)
    monkeypatch.setattr(agent_mod, "get_recent_prices", fake_get_recent_prices)

    http = httpx.AsyncClient(transport=_mock_transport(SHOPEE_PAYLOAD))
    shopee = ShopeeService(app_id="app", secret="secret", http_client=http)

    async def fake_generate_affiliate_link(url):
        assert url == "https://shopee.com.br/product/2002/1001"
        return "https://s.shopee.com.br/abc123"

    shopee.generate_affiliate_link = fake_generate_affiliate_link

    agent = MarketingAgent.__new__(MarketingAgent)
    agent.http_client = http
    agent.shopee = shopee
    agent.video = type("V", (), {"search_and_download": staticmethod(lambda *a, **k: None)})()
    agent.caption = type("C", (), {"generate": staticmethod(lambda *a, **k: "Legenda de teste")})()
    agent.telegram = type("T", (), {"send_video": staticmethod(lambda *a, **k: None)})()
    agent.scheduler = type("S", (), {"run_loop": staticmethod(lambda *a, **k: None)})()

    results = []
    orig = agent._process_product

    async def spy(product, dry_run=False):
        r = await orig(product, dry_run=dry_run)
        results.append((product.product_name, product.score, r))
        return r

    agent._process_product = spy

    asyncio.run(agent.run(dry_run=True))

    assert len(results) == 1
    nome, score, ok = results[0]
    assert nome == "Fone de Ouvido Bluetooth"
    assert 0 <= score <= 100
    assert ok is True
    assert captured["product_id"] == "1001"
    assert captured["price"] == 49.90

    asyncio.run(agent.http_client.aclose())
    asyncio.run(agent.shopee.aclose())
