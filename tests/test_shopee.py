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
                        "itemId": 222,
                        "shopId": 111,
                        "productName": "Fone",
                        "price": "49.9",
                        "priceDiscountRate": 15,
                        "commission": "3.0",
                        "sales": 120,
                        "ratingStar": "4.8",
                        "imageUrl": "https://cdn/image.jpg",
                        "productLink": "https://shopee.com.br/product/111/222",
                        "offerLink": "https://s.shopee.com.br/abc",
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
        assert "productOfferV2(shopId: 111, itemId: 222)" in payload["query"]
        assert "variables" not in payload
        return _json_response(200, corpo)

    service = _make_service(handler)
    try:
        oferta = asyncio.run(service.product_offer("111", "222"))
    finally:
        asyncio.run(_aclose(service))

    assert chamada["n"] == 1
    assert oferta["price"] == 49.9
    assert oferta["discount"] == 15
    assert oferta["commission"] == 3.0
    assert oferta["sales"] == 120
    assert oferta["ratingStar"] == 4.8
    assert oferta["imageUrl"] == "https://cdn/image.jpg"
    assert oferta["itemId"] == "222"
    assert oferta["productLink"] == "https://shopee.com.br/product/111/222"


def test_product_offer_sem_resultado():
    service = _make_service(lambda r: _json_response(200, {"data": {"productOfferV2": {"nodes": []}}}))
    try:
        with pytest.raises(ShopeeAPIError) as excinfo:
            asyncio.run(service.product_offer("1", "2"))
    finally:
        asyncio.run(_aclose(service))
    assert excinfo.value.code == "offer_not_found"


def test_search_products_normaliza_campos():
    corpo = {"data": {"productOfferV2": {"nodes": [
        {"itemId": 9, "shopId": 8, "productName": "X", "price": "10.5",
         "priceDiscountRate": 30, "sales": "7", "ratingStar": "4.5"},
    ]}}}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["variables"] == {"keyword": "fone"}
        assert "limit: 20, sortType: 2" in payload["query"]
        return _json_response(200, corpo)

    service = _make_service(handler)
    try:
        nodes = asyncio.run(service.search_products("fone"))
    finally:
        asyncio.run(_aclose(service))
    assert nodes[0]["discount"] == 30
    assert nodes[0]["price"] == 10.5
    assert nodes[0]["sales"] == 7
    assert nodes[0]["itemId"] == "9"


def test_url_de_outro_dominio_e_recusada_sem_chamar_api():
    chamada = {"n": 0}

    def handler(request):
        chamada["n"] += 1
        return _json_response(200, {})

    service = _make_service(handler)
    try:
        for url in ("https://evil.com/shopee.com.br", "http://shopee.com.br/x",
                    "https://shopee.com.br.evil.com/x", ""):
            with pytest.raises(ShopeeAPIError):
                asyncio.run(service.generate_short_link(url))
    finally:
        asyncio.run(_aclose(service))
    assert chamada["n"] == 0


def test_remove_parametros_de_tracking():
    from services.shopee import clean_shopee_url

    url = "https://shopee.com.br/p-i.1.2?utm_source=x&af_siteid=9&sp_atk=a&size=G"
    assert clean_shopee_url(url) == "https://shopee.com.br/p-i.1.2?size=G"


def test_sub_ids_invalidos():
    service = _make_service(lambda r: _json_response(200, {}))
    try:
        with pytest.raises(ShopeeAPIError, match="Máximo"):
            asyncio.run(service.generate_short_link("https://shopee.com.br/p", sub_ids=list("abcdef")))
        with pytest.raises(ShopeeAPIError, match="inválido"):
            asyncio.run(service.generate_short_link("https://shopee.com.br/p", sub_ids=["com-hifen"]))
    finally:
        asyncio.run(_aclose(service))


def test_link_recusado_sem_short_link():
    service = _make_service(lambda r: _json_response(200, {"data": {"generateShortLink": None}}))
    try:
        with pytest.raises(ShopeeAPIError) as excinfo:
            asyncio.run(service.generate_short_link("https://shopee.com.br/p"))
    finally:
        asyncio.run(_aclose(service))
    assert excinfo.value.code == "link_refused"


def test_conversion_report_pagina_por_scroll_id():
    import re

    paginas = [
        {"nodes": [{"conversionId": "c1"}], "pageInfo": {"hasNextPage": True, "scrollId": "s1"}},
        {"nodes": [{"conversionId": "c2"}], "pageInfo": {"hasNextPage": False, "scrollId": None}},
    ]
    vistos = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        q = payload["query"]
        assert "conversionReport" in q and "variables" not in payload
        start, end = map(int, re.search(r"purchaseTimeStart: (\d+), purchaseTimeEnd: (\d+)", q).groups())
        assert end - start == 7 * 86400
        m = re.search(r'scrollId: "([^"]+)"', q)
        vistos.append(m.group(1) if m else None)
        return _json_response(200, {"data": {"conversionReport": paginas[len(vistos) - 1]}})

    service = _make_service(handler)
    try:
        nodes = asyncio.run(service.conversion_report(7))
    finally:
        asyncio.run(_aclose(service))

    assert [n["conversionId"] for n in nodes] == ["c1", "c2"]
    assert vistos == [None, "s1"]


def test_conversion_report_cai_para_variante_sem_page_info():
    erro = {"errors": [{"message": "graphql: got null for non-null", "extensions": {"code": 10010}}]}
    queries = []

    def handler(request: httpx.Request) -> httpx.Response:
        q = json.loads(request.content.decode("utf-8"))["query"]
        queries.append(q)
        if "pageInfo" in q:
            return _json_response(200, erro)
        return _json_response(200, {"data": {"conversionReport": {"nodes": [{"conversionId": "c9"}]}}})

    service = _make_service(handler)
    try:
        assert [n["conversionId"] for n in asyncio.run(service.conversion_report(7))] == ["c9"]
        n_primeira = len(queries)
        asyncio.run(service.conversion_report(7))  # já sabe a variante: 1 chamada só
    finally:
        asyncio.run(_aclose(service))
    assert n_primeira == 3
    assert len(queries) == 4


def test_conversion_report_outros_erros_nao_caem_no_fallback():
    erro = {"errors": [{"message": "wrong type", "extensions": {"code": 10010}}]}
    service = _make_service(lambda r: _json_response(200, erro))
    try:
        with pytest.raises(ShopeeAPIError, match="wrong type"):
            asyncio.run(service.conversion_report(7))
    finally:
        asyncio.run(_aclose(service))


def test_system_error_10000_e_transitorio_e_re_tenta():
    corpo_erro = {"errors": [{"message": "error [10000]: System Error", "extensions": {"code": 10000}}]}
    corpo_ok = {"data": {"productOfferV2": {"nodes": [{"itemId": 1, "productName": "X"}]}}}
    chamada = {"n": 0}

    def handler(request):
        chamada["n"] += 1
        return _json_response(200, corpo_erro if chamada["n"] < 3 else corpo_ok)

    service = _make_service(handler)
    try:
        nodes = asyncio.run(service.search_products("fone"))
    finally:
        asyncio.run(_aclose(service))
    assert chamada["n"] == 3
    assert nodes[0]["itemId"] == "1"


def test_sort_type_zero_usa_relevancia():
    def handler(request):
        payload = json.loads(request.content.decode("utf-8"))
        assert "sortType" not in payload["query"]
        return _json_response(200, {"data": {"productOfferV2": {"nodes": []}}})

    service = _make_service(handler)
    try:
        assert asyncio.run(service.search_products("fone", sort_type=0)) == []
    finally:
        asyncio.run(_aclose(service))


@pytest.fixture
def sem_espera(monkeypatch):
    from tenacity import wait_none

    monkeypatch.setattr(ShopeeService._execute.retry, "wait", wait_none())


def test_erro_de_rede_vira_shopee_api_error(sem_espera):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sem rede", request=request)

    service = _make_service(handler)
    try:
        with pytest.raises(ShopeeAPIError, match="rede") as exc:
            asyncio.run(service.generate_short_link("https://shopee.com.br/produto/123"))
    finally:
        asyncio.run(_aclose(service))
    assert exc.value.code == "network"


def test_http_503_e_429_tem_retry(sem_espera):
    respostas = [
        httpx.Response(503, text="indisponível"),
        httpx.Response(429, text="devagar"),
        _json_response(200, {"data": {"generateShortLink": {"shortLink": "https://shope.ee/ok"}}}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return respostas.pop(0)

    service = _make_service(handler)
    try:
        assert asyncio.run(service.generate_short_link("https://shopee.com.br/produto/123")) == "https://shope.ee/ok"
    finally:
        asyncio.run(_aclose(service))
    assert respostas == []


def test_http_400_nao_tem_retry(sem_espera):
    chamadas = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        chamadas["n"] += 1
        return httpx.Response(400, text="ruim")

    service = _make_service(handler)
    try:
        with pytest.raises(ShopeeAPIError, match="HTTP 400"):
            asyncio.run(service.generate_short_link("https://shopee.com.br/produto/123"))
    finally:
        asyncio.run(_aclose(service))
    assert chamadas["n"] == 1


def test_resposta_que_nao_e_json_vira_shopee_api_error(sem_espera):
    service = _make_service(lambda request: httpx.Response(200, text="<html>"))
    try:
        with pytest.raises(ShopeeAPIError, match="JSON"):
            asyncio.run(service.generate_short_link("https://shopee.com.br/produto/123"))
    finally:
        asyncio.run(_aclose(service))
