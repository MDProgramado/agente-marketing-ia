"""MercadoLivreAdapter (cliente HTTP do ml_service) com httpx.MockTransport. Sem rede."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from models.offer import Offer
from services.marketplaces.base import MarketplaceError
from services.marketplaces.mercadolivre import MercadoLivreAdapter, offer_from_ml

# Baixa entropia de propósito: o gitleaks do CI não confunde com segredo real.
TOKEN = "x" * 40
BASE = "http://ml-service.test:8090"
PRODUCT_URL = "https://www.mercadolivre.com.br/fone-teste/p/MLB1234567890"
SHORT = "https://meli.la/1AbCdEf"


def run(coro):
    return asyncio.run(coro)


def item(**changes):
    data = {
        "item_id": "MLB1234567890",
        "titulo": "Fone Bluetooth Teste",
        "url": PRODUCT_URL,
        "preco": 89.9,
        "preco_anterior": 119.9,
        "desconto": 25,
        "nota": 4.8,
        "vendas": 500,
        "imagem": "https://http2.mlstatic.com/D_NQ_NP_123-F.jpg",
        "patrocinado": False,
    }
    data.update(changes)
    return data


class Server:
    """Responde como o ml_service e registra as requisições."""

    def __init__(self, handler):
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)


def adapter_with(handler, **kwargs) -> tuple[MercadoLivreAdapter, Server]:
    server = Server(handler)
    return MercadoLivreAdapter(BASE, TOKEN, transport=httpx.MockTransport(server), **kwargs), server


def offers_response(*items):
    return lambda request: httpx.Response(200, json={"ofertas": list(items)})


def link_response(link=SHORT):
    return lambda request: httpx.Response(200, json={"link": link})


def ml_offer(**changes) -> Offer:
    return offer_from_ml(item(**changes))


# --- search_offers ----------------------------------------------------------


def test_search_mapeia_campos_e_envia_bearer():
    adapter, server = adapter_with(offers_response(item()))
    offers = run(adapter.search_offers("fone bluetooth", limit=5))
    run(adapter.aclose())

    assert len(offers) == 1
    o = offers[0]
    assert (o.source, o.item_id, o.title) == ("mercadolivre", "MLB1234567890", "Fone Bluetooth Teste")
    assert (o.price_now, o.price_ref, o.price_ref_type) == (89.9, 119.9, "was")
    assert (o.discount_pct, o.rating, o.sales) == (25.0, 4.8, 500)
    assert o.image.startswith("https://http2.mlstatic.com/")
    assert o.link_product == PRODUCT_URL
    assert o.shows_from_to is False  # "was" nunca vira "de" na legenda

    request = server.requests[0]
    assert request.method == "GET" and request.url.path == "/ofertas"
    assert request.url.params["termo"] == "fone bluetooth"
    assert request.url.params["limite"] == "5"
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"


def test_search_limita_o_limite_ao_maximo_do_servico():
    adapter, server = adapter_with(offers_response())
    run(adapter.search_offers("fone", limit=500))
    assert server.requests[0].url.params["limite"] == "100"


@pytest.mark.parametrize("previous", [None, 89.9, 50.0])
def test_was_so_quando_preco_anterior_maior(previous):
    o = ml_offer(preco_anterior=previous)
    assert (o.price_ref, o.price_ref_type) == (None, "none")


@pytest.mark.parametrize(
    "changes",
    [
        {"imagem": None},
        {"imagem": ""},
        {"imagem": "http://inseguro/img.jpg"},
        {"preco": None},
        {"preco": 0},
        {"preco": "89,90"},
        {"item_id": ""},
        {"titulo": ""},
        {"url": None},
        {"nota": 7},
        {"vendas": "muitas"},
        {"desconto": "25%"},
    ],
)
def test_search_descarta_ofertas_invalidas(changes):
    adapter, _ = adapter_with(offers_response(item(**changes), item(item_id="MLB777")))
    offers = run(adapter.search_offers("fone"))
    assert [o.item_id for o in offers] == ["MLB777"]


def test_search_descarta_item_que_nao_e_objeto():
    adapter, _ = adapter_with(offers_response("lixo", item()))
    assert len(run(adapter.search_offers("fone"))) == 1


@pytest.mark.parametrize("body", [{"outra": []}, {"ofertas": "x"}, ["lista"]])
def test_search_resposta_malformada(body):
    adapter, _ = adapter_with(lambda request: httpx.Response(200, json=body))
    with pytest.raises(MarketplaceError) as err:
        run(adapter.search_offers("fone"))
    assert err.value.code == "resposta_invalida"


def test_search_resposta_nao_json():
    adapter, _ = adapter_with(lambda request: httpx.Response(200, text="<html>"))
    with pytest.raises(MarketplaceError) as err:
        run(adapter.search_offers("fone"))
    assert err.value.code == "resposta_invalida"


# --- make_affiliate_link ----------------------------------------------------


def test_link_de_afiliado_do_ml_manual_nao_chama_o_servico():
    adapter, server = adapter_with(link_response())
    offer = ml_offer(url=SHORT)
    assert run(adapter.make_affiliate_link(offer, ["sub1"])) == SHORT
    assert server.requests == []


def test_link_gerado_pelo_servico_e_cacheado_por_item():
    now = [1000.0]
    adapter, server = adapter_with(link_response(), cache_hours=2, clock=lambda: now[0])
    offer = ml_offer()

    assert run(adapter.make_affiliate_link(offer, ["sub1", "sub2"])) == SHORT
    request = server.requests[0]
    assert request.method == "POST" and request.url.path == "/link"
    assert json.loads(request.content) == {"url": PRODUCT_URL}  # sub_ids ignorados
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"

    now[0] += 2 * 3600 - 1
    assert run(adapter.make_affiliate_link(offer, [])) == SHORT
    assert len(server.requests) == 1  # do cache

    now[0] += 2
    run(adapter.make_affiliate_link(offer, []))
    assert len(server.requests) == 2  # expirou


def test_cache_desligado_com_zero_horas():
    adapter, server = adapter_with(link_response(), cache_hours=0)
    offer = ml_offer()
    run(adapter.make_affiliate_link(offer, []))
    run(adapter.make_affiliate_link(offer, []))
    assert len(server.requests) == 2


def test_cache_e_por_item_id():
    adapter, server = adapter_with(link_response())
    run(adapter.make_affiliate_link(ml_offer(), []))
    run(adapter.make_affiliate_link(ml_offer(item_id="MLB777"), []))
    assert len(server.requests) == 2


@pytest.mark.parametrize("link", ["", None, "https://evil.example/x", PRODUCT_URL, "http://meli.la/x"])
def test_link_invalido_do_servico_e_recusado_e_nao_cacheado(link):
    adapter, server = adapter_with(link_response(link))
    for _ in range(2):
        with pytest.raises(MarketplaceError) as err:
            run(adapter.make_affiliate_link(ml_offer(), []))
        assert err.value.code == "link_invalido"
    assert len(server.requests) == 2


# --- erros HTTP e de rede ---------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "url_invalida"),
        (401, "nao_autorizado"),
        (429, "limite_excedido"),
        (502, "bloqueado"),
        (502, "sem_botao_afiliado"),
        (503, "cdp_indisponivel"),
        (503, "sessao_expirada"),
        (504, "tempo_esgotado"),
    ],
)
def test_erros_http_viram_marketplace_error_com_codigo(status, code):
    adapter, _ = adapter_with(lambda request: httpx.Response(status, json={"erro": code}))
    for call in (adapter.search_offers("fone"), adapter.make_affiliate_link(ml_offer(), [])):
        with pytest.raises(MarketplaceError) as err:
            run(call)
        assert err.value.code == code
        assert str(err.value) == f"ml_service: {code} (HTTP {status})"
        assert TOKEN not in str(err.value)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="Internal Server Error"),
        httpx.Response(502, json={"erro": "Código Estranho <script>"}),
        httpx.Response(502, json=["sem", "objeto"]),
    ],
)
def test_erro_http_sem_codigo_valido_usa_status(response):
    adapter, _ = adapter_with(lambda request: response)
    with pytest.raises(MarketplaceError) as err:
        run(adapter.search_offers("fone"))
    assert err.value.code == f"http_{response.status_code}"


@pytest.mark.parametrize("exc", [httpx.ConnectError("falhou"), httpx.ReadTimeout("demorou")])
def test_erro_de_rede_vira_servico_inacessivel_sem_token(exc):
    def handler(request):
        raise exc

    adapter, _ = adapter_with(handler)
    with pytest.raises(MarketplaceError) as err:
        run(adapter.make_affiliate_link(ml_offer(), []))
    assert err.value.code == "servico_inacessivel"
    assert TOKEN not in str(err.value) and BASE not in str(err.value)


# --- resto da interface -----------------------------------------------------


def test_get_offer_nao_suportado():
    adapter, _ = adapter_with(offers_response())
    with pytest.raises(NotImplementedError):
        run(adapter.get_offer("MLB1234567890"))


def test_atributos_e_aclose_fecha_o_client():
    adapter, _ = adapter_with(offers_response())
    assert adapter.source == "mercadolivre" and adapter.supports_flash is False
    run(adapter.aclose())
    assert adapter._client.is_closed


# --- correções da revisão ---------------------------------------------------


def test_needs_service_so_quando_vai_chamar_o_link():
    adapter, server = adapter_with(link_response())
    assert not adapter.needs_service(ml_offer(url=SHORT))  # já é de afiliado (/ml)
    offer = ml_offer()
    assert adapter.needs_service(offer)
    run(adapter.make_affiliate_link(offer, []))
    assert not adapter.needs_service(offer)  # agora vem do cache
    assert len(server.requests) == 1


def test_cache_descarta_links_vencidos():
    now = [1000.0]
    adapter, _ = adapter_with(link_response(), cache_hours=1, clock=lambda: now[0])
    run(adapter.make_affiliate_link(ml_offer(item_id="MLB1"), []))
    now[0] += 3601
    run(adapter.make_affiliate_link(ml_offer(item_id="MLB2"), []))
    assert list(adapter._links) == ["MLB2"]
