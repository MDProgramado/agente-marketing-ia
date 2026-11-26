"""Testes do cliente Shopee Affiliate (httpx.MockTransport)."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from services.shopee import ShopeeAPIError, ShopeeService


def _json_response(status_code: int, body: dict) -> httpx.Response:
    return httpx.Response(status_code, json=body)


def _make_service(handler, app_id: str = "app_id_teste", secret: str = "segredo_teste") -> ShopeeService:
    return ShopeeService(
        app_id=app_id,
        secret=secret,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


async def _aclose(service: ShopeeService) -> None:
    await service.aclose()


def test_generate_short_link_sucesso():
    corpo = {"data": {"generateShortLink": {"shortLink": "https://shope.ee/abc123"}}}
    chamada = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        chamada["n"] += 1
        assert str(request.url).endswith("/graphql")
        payload = json.loads(request.content.decode("utf-8"))
        assert "mutation" in payload["query"]
        variaveis = payload["variables"]["input"]
        assert variaveis["originUrl"].startswith("https://shopee.com.br")
        assert len(variaveis["subIds"]) <= 5
        return _json_response(200, corpo)

    service = _make_service(handler)
    try:
        link = asyncio.run(
            service.generate_short_link("https://shopee.com.br/produto/123", sub_ids=["a", "b"])
        )
    finally:
        asyncio.run(_aclose(service))

    assert link == "https://shope.ee/abc123"
    assert chamada["n"] == 1


def test_credenciais_invalidas_sem_retry():
    corpo = {"errors": [{"message": "Invalid Signature", "extensions": {"code": 10020}}]}
    chamada = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        chamada["n"] += 1
        return _json_response(200, corpo)

    service = _make_service(handler)
    try:
        with pytest.raises(ShopeeAPIError) as excinfo:
            asyncio.run(service.generate_short_link("https://shopee.com.br/produto/123"))
    finally:
        asyncio.run(_aclose(service))

    assert excinfo.value.code == 10020
    assert chamada["n"] == 1


def test_rate_limit_10030_com_retry():
    corpo_rate_limit = {"errors": [{"message": "Rate Limit", "extensions": {"code": 10030}}]}
    corpo_sucesso = {"data": {"generateShortLink": {"shortLink": "https://shope.ee/def456"}}}
    chamada = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        chamada["n"] += 1
        if chamada["n"] == 1:
            return _json_response(200, corpo_rate_limit)
        return _json_response(200, corpo_sucesso)

    service = _make_service(handler)
    try:
        link = asyncio.run(service.generate_short_link("https://shopee.com.br/produto/123"))
    finally:
        asyncio.run(_aclose(service))

    assert link == "https://shope.ee/def456"
    assert chamada["n"] == 2


def test_construtor_falha_sem_credenciais(monkeypatch):
    from config.settings import settings as _settings

    monkeypatch.setattr(_settings, "shopee_api_app_id", "")
    monkeypatch.setattr(_settings, "shopee_api_secret", "")
    with pytest.raises(ShopeeAPIError, match="obrigat"):
        ShopeeService()


def test_product_offer_sucesso():
    corpo = {
        "data": {
            "productOfferV2": {
                "nodes": [
                    {
                        "price": 49.9,
                        "discount": 15,
                        "commission": 3.0,
                        "sales": 120,
                        "rating": 4.8,
                        "image": "https://cdn/image.jpg",
                        "offerLink": "https://shopee.com.br/oferta",
                    }
                ]
            }
        }
    }
    chamada = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        chamada["n"] += 1
        payload = json.loads(request.content.decode("utf-8"))
        assert "productOfferV2" in payload["query"]
        assert payload["variables"]["shopId"] == "loja1"
        assert payload["variables"]["itemId"] == "item2"
        return _json_response(200, corpo)

    service = _make_service(handler)
    try:
        oferta = asyncio.run(service.product_offer("loja1", "item2"))
    finally:
        asyncio.run(_aclose(service))

    assert chamada["n"] == 1
    assert oferta["price"] == 49.9
    assert oferta["discount"] == 15
    assert oferta["commission"] == 3.0
    assert oferta["sales"] == 120
    assert oferta["rating"] == 4.8
    assert oferta["image"] == "https://cdn/image.jpg"
    assert oferta["offerLink"] == "https://shopee.com.br/oferta"


def test_conversion_report_sucesso():
    corpo = {
        "data": {
            "validatedReport": {
                "nodes": [],
                "pageInfo": {"hasNextPage": False, "scrollId": None},
            }
        }
    }
    chamada = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        chamada["n"] += 1
        payload = json.loads(request.content.decode("utf-8"))
        assert "validatedReport" in payload["query"]
        assert payload["variables"]["limit"] > 0
        return _json_response(200, corpo)

    service = _make_service(handler)
    try:
        relatorio = asyncio.run(service.conversion_report(7))
    finally:
        asyncio.run(_aclose(service))

    assert chamada["n"] == 1
    assert "validatedReport" in relatorio
