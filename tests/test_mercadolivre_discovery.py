"""Mercado Livre automático ligado no agente: rodízio de fontes, score, config e saúde. Sem rede."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import httpx
import pytest
from pydantic import ValidationError

from config.settings import Settings, settings
from core.agent import ConfigError, MarketingAgent, min_score_for, score_offer
from core.health import ML_LINK, problems, record_marketplace_result
from models.offer import Offer
from services.marketplaces.base import MarketplaceAdapter
from services.marketplaces.manual import ManualMarketplaceAdapter
from services.marketplaces.mercadolivre import MercadoLivreAdapter
from tests.test_agent_dry_run import NODE, _make_agent

NOW = datetime(2026, 11, 28, 15, 0, tzinfo=UTC)
# Baixa entropia de propósito: o gitleaks do CI não confunde com segredo real.
TOKEN = "x" * 40
ML_ITEM = {
    "item_id": "MLB1234567890",
    "titulo": "Fone Bluetooth Mercado Livre",
    "url": "https://www.mercadolivre.com.br/fone/p/MLB1234567890",
    "preco": 89.9,
    "preco_anterior": 119.9,
    "desconto": 25,
    "nota": 4.9,
    "vendas": 5000,
    "imagem": "https://http2.mlstatic.com/D_NQ_NP_123-F.jpg",
    "patrocinado": False,
}


def run(coro):
    return asyncio.run(coro)


class FakeML(MarketplaceAdapter):
    source = "mercadolivre"

    def __init__(self):
        self.searches = 0
        self.closed = False

    async def search_offers(self, keyword, limit=20):
        self.searches += 1
        return []

    async def get_offer(self, item_id, shop_id=None):
        raise NotImplementedError

    async def make_affiliate_link(self, offer, sub_ids):
        return "https://meli.la/abc"

    async def aclose(self):
        self.closed = True


def ml_service(link_status=200, link_body=None):
    """MockTransport do ml_service: /ofertas devolve ML_ITEM; /link conforme os argumentos."""
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/ofertas":
            return httpx.Response(200, json={"ofertas": [ML_ITEM]})
        return httpx.Response(link_status, json=link_body or {"link": "https://meli.la/abc"})

    return httpx.MockTransport(handler), calls


@pytest.fixture
def ml_settings(monkeypatch):
    def apply(**values):
        for name, value in values.items():
            monkeypatch.setattr(settings, name, value)

    return apply


# --- settings ---------------------------------------------------------------


def test_discovery_sources_padrao_e_so_shopee():
    assert Settings(_env_file=None).discovery_sources == ["shopee"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("shopee,mercadolivre", ["shopee", "mercadolivre"]),
        (" MercadoLivre , shopee ", ["mercadolivre", "shopee"]),
        ("shopee,shopee", ["shopee"]),
        ("mercadolivre", ["mercadolivre"]),
    ],
)
def test_discovery_sources_le_lista_separada_por_virgula(raw, expected):
    assert Settings(_env_file=None, discovery_sources=raw).discovery_sources == expected


@pytest.mark.parametrize("raw", ["", " , ", "shopee,amazon", "mercado livre"])
def test_discovery_sources_invalido(raw):
    with pytest.raises(ValidationError, match="DISCOVERY_SOURCES"):
        Settings(_env_file=None, discovery_sources=raw)


@pytest.mark.parametrize(
    ("field", "value"), [("ml_link_cache_hours", -1), ("ml_error_alert_threshold", 0)]
)
def test_numeros_do_ml_validados(field, value):
    with pytest.raises(ValidationError, match=field.upper()):
        Settings(_env_file=None, **{field: value})


# --- escolha do adapter do ML -----------------------------------------------


def test_sem_servico_o_ml_continua_manual(ml_settings):
    ml_settings(ml_service_url="", ml_service_token="", discovery_sources=["shopee"])
    assert isinstance(MarketingAgent._ml_adapter(), ManualMarketplaceAdapter)


def test_com_servico_usa_o_adapter_http(ml_settings):
    ml_settings(ml_service_url="http://ml:8090", ml_service_token=TOKEN, ml_link_cache_hours=0)
    adapter = MarketingAgent._ml_adapter()
    assert isinstance(adapter, MercadoLivreAdapter)
    run(adapter.aclose())


def test_mercadolivre_na_descoberta_sem_servico_e_config_error(ml_settings):
    ml_settings(ml_service_url="", discovery_sources=["shopee", "mercadolivre"])
    with pytest.raises(ConfigError, match="ML_SERVICE_URL"):
        MarketingAgent._ml_adapter()


@pytest.mark.parametrize("token", ["", "x" * 31])
def test_url_sem_token_valido_e_config_error(ml_settings, token):
    ml_settings(ml_service_url="http://ml:8090", ml_service_token=token)
    with pytest.raises(ConfigError, match="ML_SERVICE_TOKEN"):
        MarketingAgent._ml_adapter()


def test_ml_manual_sem_servico_nao_chama_rede():
    offer = Offer(
        source="mercadolivre", item_id="MLB1234567890", title="x", image=None,
        link_product="https://meli.la/1AbCdEf", price_now=10.0,
    )
    assert run(ManualMarketplaceAdapter().make_affiliate_link(offer, [])) == "https://meli.la/1AbCdEf"


# --- rodízio de fontes ------------------------------------------------------


def test_padrao_usa_sempre_o_marketplace_principal(fresh_db, ml_settings):
    ml_settings(discovery_sources=["shopee"])
    agent, _ = _make_agent([NODE])
    ml = FakeML()
    agent.extra_adapters = {"mercadolivre": ml}
    for _ in range(3):
        run(agent.run(dry_run=True, now=NOW))
    assert ml.searches == 0


def test_rodizio_alterna_shopee_e_mercadolivre(fresh_db, ml_settings):
    ml_settings(discovery_sources=["shopee", "mercadolivre"])
    agent, _ = _make_agent([NODE])
    ml = FakeML()
    agent.extra_adapters = {"mercadolivre": ml}
    sources = [agent._next_discovery_adapter().source for _ in range(4)]
    assert sources == ["shopee", "mercadolivre", "shopee", "mercadolivre"]
    assert agent._next_discovery_adapter() is agent.marketplace  # 5º ciclo: Shopee de novo


def test_ciclo_do_ml_agenda_oferta_do_servico(fresh_db, ml_settings):
    ml_settings(discovery_sources=["mercadolivre"])
    transport, calls = ml_service()
    agent, shopee_calls = _make_agent([NODE])
    agent.extra_adapters = {"mercadolivre": MercadoLivreAdapter("http://ml:8090", TOKEN, transport=transport)}

    assert run(agent.run(now=NOW)) == 1
    assert calls == ["/ofertas", "/link"]
    assert shopee_calls["links"] == []


# --- score por fonte --------------------------------------------------------


def _offer(source, commission=None):
    return Offer(
        source=source, item_id="1", title="x", image=None, link_product=None, price_now=10.0,
        discount_pct=100, rating=5, sales=1000, commission=commission,
    )


def test_ml_sem_comissao_alcanca_score_maximo():
    assert score_offer(_offer("mercadolivre")) == 100
    assert score_offer(_offer("shopee")) == 90  # Shopee sem comissão continua perdendo o peso


def test_score_da_shopee_inalterado():
    assert score_offer(_offer("shopee", commission=50)) == 100


# --- ML_MIN_SCORE -----------------------------------------------------------


def test_ml_min_score_padrao_e_vazio():
    assert Settings(_env_file=None).ml_min_score is None
    assert Settings(_env_file=None, ml_min_score="").ml_min_score is None
    assert Settings(_env_file=None, ml_min_score="70").ml_min_score == 70


@pytest.mark.parametrize("value", [-1, 101])
def test_ml_min_score_fora_da_faixa(value):
    with pytest.raises(ValidationError, match="ML_MIN_SCORE"):
        Settings(_env_file=None, ml_min_score=value)


def test_min_score_for_sem_ml_min_score_usa_min_score(ml_settings):
    ml_settings(min_score=75, ml_min_score=None)
    assert min_score_for(_offer("mercadolivre")) == 75
    assert min_score_for(_offer("shopee")) == 75


def test_min_score_for_com_ml_min_score_vale_so_para_o_ml(ml_settings):
    ml_settings(min_score=75, ml_min_score=30)
    assert min_score_for(_offer("mercadolivre")) == 30
    assert min_score_for(_offer("shopee")) == 75


def _medium_offer(source, item_id):
    # Nota 5 e 30% de desconto, sem vendas nem comissão: score 40 no ML
    # (peso da comissão redistribuído) e 36 na Shopee.
    return Offer(
        source=source, item_id=item_id, title=f"Produto {item_id}", image="https://cdn/img.jpg",
        link_product="https://www.mercadolivre.com.br/x/p/MLB123" if source == "mercadolivre"
        else "https://shopee.com.br/product/1/2",
        price_now=10.0, discount_pct=30, rating=5,
    )


def _process(agent, offer):
    return run(agent._process_offer(offer, "grupo_tecnologia", dry_run=True, now=NOW))


def test_sem_ml_min_score_o_ml_usa_min_score(fresh_db, ml_settings):
    ml_settings(min_score=75, ml_min_score=None)
    agent, _ = _make_agent([NODE])
    agent.extra_adapters = {"mercadolivre": FakeML()}
    ml = _medium_offer("mercadolivre", "MLB123")
    assert score_offer(ml) == 40
    assert _process(agent, ml) is False
    assert "score 40 < 75" in agent.last_skip_reason


def test_ml_min_score_libera_o_ml_e_nao_afeta_a_shopee(fresh_db, ml_settings):
    ml_settings(min_score=75, ml_min_score=30)
    agent, _ = _make_agent([NODE])
    agent.extra_adapters = {"mercadolivre": FakeML()}

    assert _process(agent, _medium_offer("mercadolivre", "MLB123")) is True

    shopee = _medium_offer("shopee", "2")
    assert score_offer(shopee) == 36  # passaria em 30, mas a Shopee continua em 75
    assert _process(agent, shopee) is False
    assert "score 36 < 75" in agent.last_skip_reason


# --- saúde ------------------------------------------------------------------


def test_sessao_expirada_no_link_alerta_no_primeiro_erro(fresh_db, ml_settings):
    ml_settings(discovery_sources=["mercadolivre"], ml_error_alert_threshold=3)
    transport, _ = ml_service(503, {"erro": "sessao_expirada"})
    agent, _ = _make_agent([NODE])
    agent.extra_adapters = {"mercadolivre": MercadoLivreAdapter("http://ml:8090", TOKEN, transport=transport)}

    assert run(agent.run(now=NOW)) == 0
    found = run(problems(NOW))
    assert any("sessão do Chrome" in p for p in found)
    assert not any(TOKEN in p for p in found)


def test_link_gerado_zera_o_alerta_de_sessao(fresh_db, ml_settings):
    ml_settings(discovery_sources=["mercadolivre"])
    run(record_marketplace_result(ML_LINK, ok=False, error="ml_service: sessao_expirada (HTTP 503)",
                                  code="sessao_expirada"))
    assert any("sessão do Chrome" in p for p in run(problems(NOW)))

    transport, _ = ml_service()
    agent, _ = _make_agent([NODE])
    agent.extra_adapters = {"mercadolivre": MercadoLivreAdapter("http://ml:8090", TOKEN, transport=transport)}
    assert run(agent.run(now=NOW)) == 1
    assert not any("Mercado Livre" in p for p in run(problems(NOW)))


def test_erros_da_busca_ml_alertam_no_limiar(fresh_db, ml_settings):
    ml_settings(ml_error_alert_threshold=2)
    run(record_marketplace_result("mercadolivre", ok=False, error="ml_service: bloqueado (HTTP 502)",
                                  code="bloqueado"))
    assert not any("Mercado Livre" in p for p in run(problems(NOW)))
    run(record_marketplace_result("mercadolivre", ok=False, error="ml_service: bloqueado (HTTP 502)",
                                  code="bloqueado"))
    assert any("Mercado Livre: 2 erros seguidos na busca" in p for p in run(problems(NOW)))


def test_falha_de_busca_do_ml_conta_no_contador_do_ml(fresh_db, ml_settings):
    ml_settings(discovery_sources=["mercadolivre"], ml_error_alert_threshold=1)
    transport = httpx.MockTransport(lambda request: httpx.Response(503, json={"erro": "cdp_indisponivel"}))
    agent, _ = _make_agent([NODE])
    agent.extra_adapters = {"mercadolivre": MercadoLivreAdapter("http://ml:8090", TOKEN, transport=transport)}
    assert run(agent.run(now=NOW)) == 0
    assert any("cdp_indisponivel" in p for p in run(problems(NOW)))


# --- recursos ---------------------------------------------------------------


def test_aclose_fecha_os_adapters_extras():
    agent, _ = _make_agent([NODE])
    ml = FakeML()
    agent.extra_adapters = {"mercadolivre": ml}
    run(agent.aclose())
    assert ml.closed


def test_link_do_cache_nao_zera_o_alerta_de_sessao(fresh_db, ml_settings):
    # Um meli.la em cache não prova que a sessão do Chrome voltou.
    ml_settings(discovery_sources=["mercadolivre"])
    transport, calls = ml_service()
    adapter = MercadoLivreAdapter("http://ml:8090", TOKEN, transport=transport)
    offer = asyncio.run(adapter.search_offers("fone"))[0]
    run(adapter.make_affiliate_link(offer, []))  # agora está em cache
    run(record_marketplace_result(ML_LINK, ok=False, error="ml_service: sessao_expirada (HTTP 503)",
                                  code="sessao_expirada"))

    agent, _ = _make_agent([NODE])
    agent.extra_adapters = {"mercadolivre": adapter}
    assert run(agent._resolve_affiliate_link(offer, [])) == "https://meli.la/abc"
    assert calls.count("/link") == 1
    assert any("sessão do Chrome" in p for p in run(problems(NOW)))
