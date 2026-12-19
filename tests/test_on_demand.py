"""Busca e publicação sob demanda: ferramentas MCP (core/operator.py) e o job do agente (core/on_demand.py).

Marketplaces falsos, sem rede. O MCP e o agente conversam pelo banco, como em produção.
"""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.operator as op
from config.routing import CATEGORIES, GROUPS
from config.settings import settings
from core.on_demand import OnDemandJob, offer_from_json, offer_to_json
from mcp_server.server import server
from models.db import AuditLog, OnDemandOffer, OnDemandRequest, ScheduledPost
from models.offer import Offer
from tests.test_agent_dry_run import _make_agent

ALL = {g: f"-100{i}" for i, g in enumerate(GROUPS)}


def run(coro):
    return asyncio.run(coro)


def offer(item_id: str, title: str, source: str = "shopee", **kw) -> Offer:
    data = {
        "source": source, "item_id": item_id, "title": title, "image": "https://cdn/img.jpg",
        "link_product": (f"https://www.mercadolivre.com.br/p/{item_id}" if source == "mercadolivre"
                         else f"https://shopee.com.br/product/1/{item_id}"),
        "price_now": 99.9, "discount_pct": 50, "rating": 4.9, "sales": 10000,
        "commission": 50.0 if source == "shopee" else None,
    }
    data.update(kw)
    return Offer(**data)


class FakeShopee:
    source = "shopee"

    def __init__(self, offers):
        self.offers, self.keywords = offers, []

    async def search_offers(self, keyword, limit=20):
        self.keywords.append(keyword)
        return list(self.offers)

    async def make_affiliate_link(self, offer, sub_ids):
        return "https://s.shopee.com.br/curto1"

    async def aclose(self):
        pass


class FakeML:
    source = "mercadolivre"

    def __init__(self, offers):
        self.offers, self.calls = offers, []

    async def search_offers(self, keyword, limit=20):
        self.calls.append(("termo", keyword))
        return list(self.offers)

    async def search_category(self, category_id, limit=20):
        self.calls.append(("categoria", category_id))
        return list(self.offers)

    async def make_affiliate_link(self, offer, sub_ids):
        return "https://meli.la/abc123"

    async def aclose(self):
        pass


@pytest.fixture
def setup(fresh_db, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", dict(ALL))
    monkeypatch.setattr(op, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(op, "WAIT_SECONDS", 3.0)
    agent, _ = _make_agent([])
    shopee = FakeShopee([offer("1", "Secador de Cabelo 2000W"), offer("2", "Air Fryer 4L Mondial")])
    ml = FakeML([offer("MLB1", "Secador de Cabelo Taiff", source="mercadolivre")])
    agent.marketplace = shopee
    agent.extra_adapters = {"mercadolivre": ml}
    return agent, shopee, ml


async def _with_agent(agent, call, now=None):
    """Roda a ferramenta (que espera no banco) junto com o job do agente, como em produção."""
    job = OnDemandJob(agent)

    async def worker():
        for _ in range(300):
            if await job.tick(now=now):
                return
            await asyncio.sleep(0.01)

    result, _ = await asyncio.gather(call, worker())
    return result


async def _rows(model):
    async with AsyncSession(op.engine) as s:
        return (await s.execute(select(model).order_by(model.id))).scalars().all()


def test_busca_por_categoria_nos_dois_marketplaces(setup):
    agent, shopee, ml = setup
    result = run(_with_agent(agent, op.search_offers("beleza", "ambos", 5)))
    assert shopee.keywords and shopee.keywords[0] in CATEGORIES["beleza"].shopee
    assert ml.calls == [("categoria", "MLB1246")]  # o id da categoria, só Full no ml_service
    titles = {o["title"]: o for o in result["offers"]}
    # "Air Fryer" veio na busca de beleza: a categoria é conferida pelo título.
    assert titles["Air Fryer 4L Mondial"]["groups"] == ["grupo_eletrodomesticos"]
    assert titles["Secador de Cabelo 2000W"]["groups"] == ["grupo_mulher"]
    assert {o["source"] for o in result["offers"]} == {"shopee", "mercadolivre"}
    assert all(o["id"].startswith("b") and o["score"] >= settings.min_score for o in result["offers"])
    assert run(_rows(ScheduledPost)) == []  # buscar não publica nada


def test_busca_por_termo_livre(setup):
    agent, shopee, ml = setup
    result = run(_with_agent(agent, op.search_offers("secador de cabelo", "mercadolivre", 3)))
    assert ml.calls == [("termo", "secador de cabelo")] and shopee.keywords == []
    assert [o["title"] for o in result["offers"]] == ["Secador de Cabelo Taiff"]
    assert result["category"] is None


def test_filtros_do_ciclo(setup, monkeypatch):
    agent, shopee, _ = setup
    shopee.offers = [
        offer("1", "Secador de Cabelo 2000W"),
        offer("3", "Chapinha Profissional", discount_pct=5),  # abaixo do desconto mínimo da Shopee
        offer("4", "Base Líquida Matte", sales=1, rating=1.0, discount_pct=15, commission=0.1),  # score baixo
        offer("5", "Produto Sem Categoria Clara"),
    ]
    result = run(_with_agent(agent, op.search_offers("maquiagem", "shopee", 10)))
    assert [o["title"] for o in result["offers"]] == ["Secador de Cabelo 2000W"]
    assert result["discarded"] == {"score abaixo do mínimo": 1, "sem categoria pelo título": 1}


def test_dedup_descarta_grupo_com_o_item_na_fila(setup):
    agent, shopee, _ = setup
    shopee.offers = [offer("1", "Secador de Cabelo 2000W")]
    first = run(_with_agent(agent, op.search_offers("beleza", "shopee", 5)))
    run(_with_agent(agent, op.publish_offers([first["offers"][0]["id"]])))
    again = run(_with_agent(agent, op.search_offers("beleza", "shopee", 5)))
    assert again["offers"] == []
    assert again["discarded"] == {"sem grupo livre (sem canal, já na fila ou em cooldown)": 1}


def test_publica_pelo_fluxo_normal_e_nao_repete(setup):
    agent, shopee, _ = setup
    shopee.offers = [offer("2", "Air Fryer 4L Mondial")]
    found = run(_with_agent(agent, op.search_offers("air fryer", "shopee", 5)))
    oid = found["offers"][0]["id"]
    result = run(_with_agent(agent, op.publish_offers([oid, "b999"])))["results"]
    [group] = result[oid]["groups"]
    assert group["group"] == "grupo_eletrodomesticos" and group["post_id"] and group["reason"] is None
    assert result["b999"] == {"error": "oferta não encontrada"}
    posts = run(_rows(ScheduledPost))
    assert [(p.niche, p.status, p.affiliate_link) for p in posts] == [
        ("grupo_eletrodomesticos", "pending", "https://s.shopee.com.br/curto1"),
    ]
    again = run(_with_agent(agent, op.publish_offers([oid])))["results"]
    assert again[oid] == {"error": "oferta já publicada por outro pedido"}


def test_oferta_vence_em_duas_horas(setup):
    agent, shopee, _ = setup
    now = datetime.now(UTC)
    found = run(_with_agent(agent, op.search_offers("beleza", "shopee", 5), now=now))
    oid = found["offers"][0]["id"]
    late = run(_with_agent(agent, op.publish_offers([oid]), now=now + timedelta(hours=2, minutes=1)))
    assert late["results"][oid] == {"error": "a busca venceu (mais de 2 horas); busque de novo"}
    assert run(_rows(ScheduledPost)) == []


@pytest.mark.parametrize(("ids", "message"), [
    ([], "lista de 1 a 10"),
    (["x1"], "id inválido"),
    (["b1"] * 11, "lista de 1 a 10"),
    ("b1", "lista de 1 a 10"),
])
def test_publish_offers_valida_os_ids(setup, ids, message):
    with pytest.raises(op.OperatorError, match=message):
        run(op.publish_offers(ids))
    assert run(_rows(OnDemandRequest)) == []


@pytest.mark.parametrize(("args", "message"), [
    (("x", "ambos", 5), "query"),
    (("beleza", "amazon", 5), "source"),
    (("beleza", "ambos", 0), "limit"),
    (("beleza", "ambos", 11), "limit"),
])
def test_search_offers_valida(setup, args, message):
    with pytest.raises(op.OperatorError, match=message):
        run(op.search_offers(*args))


def test_limite_de_buscas_por_hora(setup):
    async def fill():
        async with AsyncSession(op.engine) as s:
            for _ in range(op.SEARCHES_PER_HOUR):
                s.add(OnDemandRequest(kind="search", status="done"))
            s.add(OnDemandRequest(kind="search", status="done", created_at=datetime.now(UTC) - timedelta(hours=2)))
            await s.commit()

    run(fill())
    with pytest.raises(op.OperatorError, match="limite de 10 buscas por hora"):
        run(op.search_offers("beleza"))


def test_sem_agente_o_pedido_expira_e_nada_e_feito(setup, monkeypatch):
    monkeypatch.setattr(op, "WAIT_SECONDS", 0.05)
    with pytest.raises(op.OperatorError, match="não respondeu"):
        run(op.search_offers("beleza"))
    agent, *_ = setup
    assert run(OnDemandJob(agent).tick()) is False  # o agente não executa o pedido abandonado
    assert [r.status for r in run(_rows(OnDemandRequest))] == ["expired"]


def test_ml_sem_ml_service_vira_nota(setup):
    agent, *_ = setup
    agent.extra_adapters = {}
    result = run(_with_agent(agent, op.search_offers("beleza", "ambos", 5)))
    assert any("ml_service não configurado" in n for n in result["notes"])
    assert {o["source"] for o in result["offers"]} == {"shopee"}


def test_pedido_interrompido_vira_erro(setup):
    async def stuck():
        async with AsyncSession(op.engine) as s:
            s.add(OnDemandRequest(kind="search", status="running"))
            await s.commit()

    run(stuck())
    assert run(OnDemandJob.recover_interrupted()) == 1
    assert [r.status for r in run(_rows(OnDemandRequest))] == ["error"]


def test_ferramentas_pelo_servidor_ficam_auditadas(setup):
    agent, *_ = setup
    found = run(_with_agent(agent, server.call_tool("search_offers", {"query": "beleza", "source": "shopee"})))
    assert not getattr(found, "is_error", False)
    row = run(_rows(OnDemandOffer))[0]
    run(_with_agent(agent, server.call_tool("publish_offers", {"ids": [f"b{row.id}"]})))

    async def audit():
        async with AsyncSession(op.engine) as s:
            rows = (await s.execute(select(AuditLog).order_by(AuditLog.id))).scalars()
            return [(a.tool, a.ok, a.actor) for a in rows]

    assert run(audit()) == [("search_offers", True, "hermes"), ("publish_offers", True, "hermes")]
    assert json.loads(run(_rows(OnDemandRequest))[0].args)["query"] == "beleza"


def test_oferta_sobrevive_ao_banco():
    o = offer("1", "Secador", coupon_code="X", coupon_valid_until=datetime(2026, 12, 31, tzinfo=UTC))
    assert offer_from_json(offer_to_json(o)) == o


# --- correções da auditoria ---

def test_termo_livre_usa_a_categoria_do_termo_como_reserva(setup):
    agent, shopee, _ = setup
    shopee.offers = [offer("1", "Fritadeira Elétrica Sem Óleo 4L Mondial"), offer("2", "Air Fryer 4L Mondial")]
    result = run(_with_agent(agent, op.search_offers("air fryer", "shopee", 5)))
    assert {o["title"]: o["groups"] for o in result["offers"]} == {
        "Fritadeira Elétrica Sem Óleo 4L Mondial": ["grupo_eletrodomesticos"],
        "Air Fryer 4L Mondial": ["grupo_eletrodomesticos"],
    }
    assert result["discarded"] == {}


def test_busca_nao_oferece_o_que_nao_pode_ser_publicado(setup):
    agent, shopee, ml = setup
    shopee.offers = [offer("1", "Secador de Cabelo 2000W", image=None)]
    ml.offers = [offer("MLB1", "Secador de Cabelo Taiff", source="mercadolivre", link_product=None)]
    result = run(_with_agent(agent, op.search_offers("beleza", "ambos", 5)))
    assert result["offers"] == []
    assert result["discarded"] == {"sem imagem ou sem link do produto": 2}


def test_erro_inesperado_numa_fonte_nao_derruba_a_outra(setup):
    agent, shopee, _ = setup

    async def boom(keyword, limit=20):
        raise RuntimeError("falha qualquer")

    shopee.search_offers = boom
    result = run(_with_agent(agent, op.search_offers("beleza", "ambos", 5)))
    assert [o["source"] for o in result["offers"]] == ["mercadolivre"]
    assert "shopee: erro RuntimeError" in result["notes"]


def _shopee_with_price(shopee, price):
    async def get_offer(item_id, shop_id=None):
        return offer(item_id, "Air Fryer 4L Mondial", shop_id=shop_id, price_now=price)

    shopee.get_offer = get_offer


def test_preco_que_subiu_nao_e_publicado(setup):
    agent, shopee, _ = setup
    shopee.offers = [offer("2", "Air Fryer 4L Mondial", shop_id="9", price_now=99.9)]
    oid = run(_with_agent(agent, op.search_offers("air fryer", "shopee", 5)))["offers"][0]["id"]
    _shopee_with_price(shopee, 199.9)
    result = run(_with_agent(agent, op.publish_offers([oid])))["results"][oid]
    assert result["error"] == "o preço mudou de R$ 99.90 para R$ 199.90; busque de novo"
    assert run(_rows(ScheduledPost)) == []
    # Nada saiu: a oferta continua disponível se o preço voltar.
    _shopee_with_price(shopee, 89.9)
    result = run(_with_agent(agent, op.publish_offers([oid])))["results"][oid]
    assert result["price"] == 89.9 and result["price_note"] == "preço conferido agora"
    [post] = run(_rows(ScheduledPost))
    assert post.price == 89.9


def test_o_mesmo_id_em_dois_pedidos_publica_uma_vez(setup):
    agent, shopee, _ = setup
    shopee.offers = [offer("2", "Air Fryer 4L Mondial")]
    oid = run(_with_agent(agent, op.search_offers("air fryer", "shopee", 5)))["offers"][0]["id"]
    job = OnDemandJob(agent)

    async def both():
        now = datetime.now(UTC)
        return await asyncio.gather(job.publish({"ids": [oid]}, now), job.publish({"ids": [oid]}, now))

    first, second = run(both())
    outcomes = sorted(["error" in first["results"][oid], "error" in second["results"][oid]])
    assert outcomes == [False, True]
    assert len(run(_rows(ScheduledPost))) == 1


def test_falha_na_recuperacao_nao_mata_o_laco(setup, monkeypatch):
    import core.on_demand as od

    agent, *_ = setup
    monkeypatch.setattr(od, "POLL_SECONDS", 0.01)
    job, calls = OnDemandJob(agent), {"recover": 0, "tick": 0}

    async def recover():
        calls["recover"] += 1
        if calls["recover"] == 1:
            raise RuntimeError("database is locked")
        return 0

    async def tick(now=None):
        calls["tick"] += 1
        return False

    monkeypatch.setattr(job, "recover_interrupted", recover)
    monkeypatch.setattr(job, "tick", tick)

    async def go():
        task = asyncio.create_task(job.run_loop())
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(go())
    assert calls["recover"] == 2 and calls["tick"] >= 1
