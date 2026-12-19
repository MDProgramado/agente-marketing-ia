"""Rodízio das buscas do ciclo (core/rotation.py e MarketingAgent._pick_rule). Sem rede."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from config.routing import GROUPS, SEARCH_RULES
from config.settings import settings
from core import rotation
from core.agent import MarketingAgent
from tests.test_agent_dry_run import _make_agent

NOW = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def all_groups(monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {g: f"-100{i}" for i, g in enumerate(GROUPS)})


def _categories(source: str) -> set[str]:
    active = MarketingAgent.active_categories()
    return {r.category for r in SEARCH_RULES if r.source == source and r.category in active}


def _agent(monkeypatch, source: str):
    """Agente de teste com o rodízio real; registra cada busca feita."""
    agent, _ = _make_agent([])
    del agent._pick_rule  # _make_agent fixa a regra: aqui vale o rodízio
    searched = []

    async def search(adapter, rule):
        searched.append(rule)
        return []

    monkeypatch.setattr(agent, "_search", search)
    monkeypatch.setattr(settings, "discovery_sources", [source])
    if source == "mercadolivre":
        class FakeML:
            source = "mercadolivre"

            async def aclose(self):
                pass

        agent.extra_adapters = {"mercadolivre": FakeML()}
    return agent, searched


@pytest.mark.parametrize("source", ["shopee", "mercadolivre"])
def test_cada_categoria_ativa_e_buscada_uma_vez(fresh_db, all_groups, monkeypatch, source):
    agent, searched = _agent(monkeypatch, source)
    categories = _categories(source)
    for i in range(len(categories)):
        run(agent.run(now=NOW + timedelta(minutes=i)))
    assert sorted(r.category for r in searched) == sorted(categories)


def test_rodizio_continua_depois_de_recriar_o_agente(fresh_db, all_groups, monkeypatch):
    categories = _categories("shopee")
    half = len(categories) // 2
    agent, first = _agent(monkeypatch, "shopee")
    for i in range(half):
        run(agent.run(now=NOW + timedelta(minutes=i)))
    agent, rest = _agent(monkeypatch, "shopee")  # outro processo: só o banco lembra
    for i in range(half, len(categories)):
        run(agent.run(now=NOW + timedelta(minutes=i)))
    assert {r.category for r in first} | {r.category for r in rest} == categories
    assert not {r.category for r in first} & {r.category for r in rest}


def test_dentro_da_categoria_a_busca_mais_antiga_sai_primeiro(fresh_db, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    pet = [r.query for r in SEARCH_RULES if r.source == "shopee" and r.category == "pet"]
    agent, searched = _agent(monkeypatch, "shopee")
    for i in range(len(pet)):
        run(agent.run(now=NOW + timedelta(minutes=i)))
    assert sorted(r.query for r in searched) == sorted(pet)  # todas, sem repetir
    run(agent.run(now=NOW + timedelta(hours=1)))
    assert searched[-1].query == searched[0].query  # a mais antiga volta primeiro


def test_categoria_nunca_buscada_vem_antes(fresh_db, all_groups, monkeypatch):
    for i, rule in enumerate(r for r in SEARCH_RULES if r.source == "shopee" and r.category != "pet"):
        run(rotation.mark("shopee", rule.query, NOW - timedelta(minutes=i)))
    agent, searched = _agent(monkeypatch, "shopee")
    run(agent.run(now=NOW))
    assert searched[0].category == "pet"


def test_dry_run_nao_grava_e_registra_no_log(fresh_db, all_groups, monkeypatch, caplog_loguru):
    agent, searched = _agent(monkeypatch, "shopee")
    run(agent.run(dry_run=True, now=NOW))
    assert run(rotation.load("shopee")) == {}
    assert f"🔁 Rodízio: {searched[0].category} / {searched[0].query} (última vez: nunca)" in caplog_loguru.text
    run(agent.run(now=NOW))
    rule = searched[1]
    assert run(rotation.load("shopee")) == {rule.query: NOW}
    # Só a categoria desta busca ficou para trás (há 30 dias): ela volta e o log mostra a data local.
    for r in SEARCH_RULES:
        if r.source == "shopee":
            run(rotation.mark("shopee", r.query, NOW if r.category != rule.category else NOW - timedelta(days=30)))
    run(rotation.mark("shopee", rule.query, NOW - timedelta(days=31)))
    run(agent.run(now=NOW + timedelta(minutes=1)))
    assert searched[2] == rule
    assert f"🔁 Rodízio: {rule.category} / {rule.query} (última vez: 09/11 12:00)" in caplog_loguru.text


def test_data_no_futuro_nao_tira_a_categoria_do_rodizio(fresh_db, all_groups, monkeypatch):
    # Relógio adiantado gravou datas de daqui a um ano; depois de corrigido, o pet
    # tem de voltar ao rodízio em vez de ficar um ano esperando.
    for rule in SEARCH_RULES:
        if rule.source == "shopee" and rule.category == "pet":
            run(rotation.mark("shopee", rule.query, NOW + timedelta(days=365)))
    agent, searched = _agent(monkeypatch, "shopee")
    categories = _categories("shopee")
    for i in range(2 * len(categories)):
        run(agent.run(now=NOW + timedelta(minutes=i)))
    assert "pet" in {r.category for r in searched}


def test_busca_que_falha_tambem_passa_a_vez(fresh_db, all_groups, monkeypatch):
    from services.marketplaces.base import MarketplaceError

    agent, _ = _agent(monkeypatch, "shopee")
    failed = []

    async def search(adapter, rule):
        failed.append(rule)
        raise MarketplaceError("fora do ar")

    monkeypatch.setattr(agent, "_search", search)
    run(agent.run(now=NOW))
    assert run(rotation.load("shopee")) == {failed[0].query: NOW}
