"""Fluxo do agente com Shopee mockada (não envia, não chama LLM real)."""
from __future__ import annotations

import asyncio

import httpx
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
from core.agent import MarketingAgent
from models.db import PriceHistory, ScheduledPost
from services.shopee import ShopeeService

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


def _make_agent(nodes, links=None):
    calls = {"links": []}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": {"productOfferV2": {"nodes": nodes}}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    shopee = ShopeeService(app_id="app", secret="secret", http_client=http)

    async def fake_link(url, sub_ids=None):
        calls["links"].append(url)
        return "https://s.shopee.com.br/curto1"

    shopee.generate_affiliate_link = fake_link

    agent = MarketingAgent.__new__(MarketingAgent)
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
    agent, _ = _make_agent([NODE])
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

    # Segundo ciclo com o mesmo produto: não agenda de novo.
    assert asyncio.run(agent.run()) == 0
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
        return None

    agent.shopee.generate_affiliate_link = refused
    assert asyncio.run(agent.run()) == 0
    assert asyncio.run(_all(ScheduledPost)) == []


def test_score_baixo_e_sem_imagem_sao_ignorados(fresh_db):
    fraco = {**NODE, "itemId": 1, "sales": 0, "ratingStar": "1", "priceDiscountRate": 0, "commission": "0"}
    sem_imagem = {**NODE, "itemId": 2, "productName": "Sem imagem", "imageUrl": None}
    agent, _ = _make_agent([fraco, sem_imagem])
    assert asyncio.run(agent.run()) == 0
