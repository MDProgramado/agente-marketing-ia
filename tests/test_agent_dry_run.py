"""Fluxo do agente com Shopee mockada (não envia, não chama LLM real)."""
from __future__ import annotations

import asyncio
import json

import httpx
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
from config.routing import SEARCH_RULES
from core.agent import MarketingAgent
from models.db import PriceHistory, ScheduledPost, SentProduct
from services.shopee import ShopeeAPIError, ShopeeService

NODE = {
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


class FakeCaption:
    async def generate(self, product, tone="entusiasmado"):
        return "Som top 🎧 promoção imperdível https://golpe.com"


class FakeTelegram:
    def __init__(self):
        self.sent = []

    async def send_photo(self, chat_id, photo_url, caption):
        self.sent.append((chat_id, photo_url, caption))
        return len(self.sent)

    async def send_message(self, chat_id, text):
        self.sent.append((chat_id, None, text))
        return len(self.sent)


_TECH = {("shopee", "fone bluetooth"), ("mercadolivre", "MLB1000")}
TECH_RULES = {r.source: r for r in SEARCH_RULES if (r.source, r.query) in _TECH}


def _make_agent(nodes, links=None):
    calls = {"links": []}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": {"productOfferV2": {"nodes": nodes}}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    shopee = ShopeeService(app_id="app", secret="secret", http_client=http)

    async def fake_link(url, sub_ids=None):
        calls["links"].append(url)
        calls.setdefault("sub_ids", []).append(sub_ids)
        return "https://s.shopee.com.br/curto1"

    shopee.generate_short_link = fake_link

    agent = MarketingAgent.__new__(MarketingAgent)
    # Ciclo determinístico: as ofertas de teste são fones (grupo_tecnologia, com canal no conftest).
    agent._pick_rule = lambda source: TECH_RULES[source]
    agent.http_client = http
    agent.shopee = shopee
    agent.caption = FakeCaption()
    agent.telegram = FakeTelegram()
    return agent, calls


async def _all(model):
    async with AsyncSession(agent_mod.engine) as s:
        return (await s.execute(select(model))).scalars().all()


def test_dry_run_imprime_e_nao_grava(fresh_db):
    agent, calls = _make_agent([NODE])
    n = asyncio.run(agent.run(dry_run=True))
    assert n == 1
    assert calls["links"] == ["https://shopee.com.br/product/2002/1001"]
    assert asyncio.run(_all(ScheduledPost)) == []
    assert asyncio.run(_all(PriceHistory)) == []
    assert agent.telegram.sent == []


def test_ciclo_real_agenda_sem_enviar_e_sem_duplicar(fresh_db):
    agent, calls = _make_agent([NODE])
    assert asyncio.run(agent.run()) == 1
    posts = asyncio.run(_all(ScheduledPost))
    assert len(posts) == 1
    post = posts[0]
    assert post.status == "pending"
    assert post.image_url == "https://cdn/img.jpg"
    assert "https://s.shopee.com.br/curto1" in post.caption
    # Sem histórico de preço: a copy do LLM não pode dizer "promoção" nem trazer URL.
    assert "promo" not in post.caption.lower()
    assert "golpe.com" not in post.caption
    assert agent.telegram.sent == []  # quem envia é o scheduler
    assert len(asyncio.run(_all(PriceHistory))) == 1
    # Atribuição: grupo, canal, preço e sub_ids com o grupo (sem "grupo_") e o id do post.
    assert post.niche == "grupo_tecnologia"
    assert post.channel_id == agent_mod.settings.telegram_channels[post.niche]
    assert post.price == 49.9
    assert json.loads(post.sub_ids) == ["tg", "tecnologia", f"p{post.id}"]
    assert calls["sub_ids"] == [["tg", "tecnologia", f"p{post.id}"]]
    # O cooldown só é gravado quando o post sai (scheduler), não no agendamento.
    assert asyncio.run(_all(SentProduct)) == []

    # Segundo ciclo com o mesmo item (mesmo com outro nome): não agenda de novo.
    agent2, _ = _make_agent([{**NODE, "productName": "Nome diferente"}])
    assert asyncio.run(agent2.run()) == 0
    assert len(asyncio.run(_all(ScheduledPost))) == 1


def test_produto_sem_product_link_nao_e_postado(fresh_db):
    node = {**NODE, "productLink": None}
    agent, calls = _make_agent([node])
    assert asyncio.run(agent.run()) == 0
    assert calls["links"] == []
    assert asyncio.run(_all(ScheduledPost)) == []


def test_link_recusado_nao_e_postado(fresh_db):
    agent, _ = _make_agent([NODE])

    async def refused(url, sub_ids=None):
        raise ShopeeAPIError("recusado", code="link_refused")

    agent.shopee.generate_short_link = refused
    assert asyncio.run(agent.run()) == 0
    posts = asyncio.run(_all(ScheduledPost))
    assert [p.status for p in posts] == ["link_refused"]
    assert asyncio.run(_all(SentProduct)) == []  # pode tentar de novo no próximo ciclo


def test_score_baixo_e_sem_imagem_sao_ignorados(fresh_db):
    fraco = {**NODE, "itemId": 1, "sales": 0, "ratingStar": "1", "priceDiscountRate": 0, "commission": "0"}
    sem_imagem = {**NODE, "itemId": 2, "productName": "Sem imagem", "imageUrl": None}
    agent, _ = _make_agent([fraco, sem_imagem])
    assert asyncio.run(agent.run()) == 0


def test_agente_falha_ao_iniciar_sem_canais(monkeypatch):
    import pytest

    monkeypatch.setattr(agent_mod.settings, "telegram_channels", {})
    monkeypatch.setattr(agent_mod.settings, "telegram_chat_id", "-100antigo")
    with pytest.raises(agent_mod.ConfigError, match="TELEGRAM_CHANNELS"):
        MarketingAgent()


def test_agente_falha_ao_iniciar_sem_credenciais_shopee(monkeypatch):
    import pytest

    monkeypatch.setattr(agent_mod.settings, "shopee_api_app_id", "")
    with pytest.raises(ShopeeAPIError, match="obrigat"):
        MarketingAgent()


def test_construtor_real_monta_servicos():
    agent = MarketingAgent()
    try:
        assert agent.shopee.is_available
        assert agent.scheduler.telegram is agent.telegram
        assert agent.metrics.shopee is agent.shopee
    finally:
        asyncio.run(agent.aclose())


def test_start_dry_run_migra_e_nao_envia(fresh_db):
    agent, _ = _make_agent([NODE])
    closed = {}

    async def fake_close():
        closed["ok"] = True

    agent.aclose = fake_close
    asyncio.run(agent.start(dry_run=True))
    assert closed == {"ok": True}
    assert agent.telegram.sent == []
    assert asyncio.run(_all(ScheduledPost)) == []


def test_erro_da_shopee_na_busca_encerra_ciclo_sem_quebrar(fresh_db):
    agent, _ = _make_agent([])

    async def boom(keyword, limit=20):
        raise ShopeeAPIError("fora do ar", code="500")

    agent.shopee.search_products = boom
    assert asyncio.run(agent.run()) == 0


def test_produto_com_dados_invalidos_e_ignorado(fresh_db):
    ruim = {**NODE, "itemId": 5, "ratingStar": "9"}  # nota > 5 invalida o schema
    agent, _ = _make_agent([ruim, NODE])
    assert asyncio.run(agent.run()) == 1


def test_promocao_real_aparece_na_legenda(fresh_db):
    from datetime import UTC, datetime, timedelta

    from services.scoring import capture_price

    # Base suficiente: 7 dias de observações a R$ 100, todas com mais de 3 dias.
    for days_ago in range(4, 11):
        asyncio.run(capture_price("1001", 100.0, now=datetime.now(UTC) - timedelta(days=days_ago)))
    agent, _ = _make_agent([NODE])  # preço atual 49.90: queda de ~50%
    assert asyncio.run(agent.run()) == 1
    post = asyncio.run(_all(ScheduledPost))[0]
    assert "PROMOÇÃO" in post.caption


def test_ciclo_respeita_maximo_e_pula_nome_repetido(fresh_db, monkeypatch):
    monkeypatch.setattr(agent_mod.settings, "max_posts_per_cycle", 2)
    nodes = [
        {**NODE, "itemId": 1, "productName": "Garrafa  Térmica 900ML", "sales": 20000},
        {**NODE, "itemId": 2, "productName": "garrafa térmica 900ml", "sales": 20000},  # mesmo produto, outra loja
        {**NODE, "itemId": 3, "productName": "Copo Térmico", "sales": 900},
        {**NODE, "itemId": 4, "productName": "Squeeze", "sales": 15000},
    ]
    agent, _ = _make_agent(nodes)
    assert asyncio.run(agent.run()) == 2
    names = sorted(p.product_name for p in asyncio.run(_all(ScheduledPost)))
    # Os dois de maior score, sem repetir a garrafa.
    assert names == ["Garrafa  Térmica 900ML", "Squeeze"]
