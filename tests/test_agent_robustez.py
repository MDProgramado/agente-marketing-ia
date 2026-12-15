"""Falhas no meio do ciclo não travam o produto; cooldown só conta o que saiu. Sem rede."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.operator as op
from config.settings import engine
from core.health import marketplace_errors
from core.scheduler import SchedulerService
from models.db import ScheduledPost, SentProduct
from services.shopee import ShopeeService
from tests.test_agent_dry_run import NODE, _make_agent

NOW = datetime(2026, 11, 28, 15, 0, tzinfo=UTC)


def run(coro):
    return asyncio.run(coro)


async def _posts():
    async with AsyncSession(engine) as s:
        return (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars().all()


async def _sent():
    async with AsyncSession(engine) as s:
        return (await s.execute(select(SentProduct))).scalars().all()


@pytest.fixture
def sem_espera(monkeypatch):
    from tenacity import wait_none

    monkeypatch.setattr(ShopeeService._execute.retry, "wait", wait_none())


def test_erro_inesperado_no_link_nao_deixa_rascunho_orfao(fresh_db):
    agent, _ = _make_agent([NODE])

    async def boom(url, sub_ids=None):
        raise RuntimeError("caiu")

    agent.shopee.generate_short_link = boom
    assert run(agent.run(now=NOW)) == 0
    assert [p.status for p in run(_posts())] == ["failed"]

    agent2, _ = _make_agent([NODE])
    assert run(agent2.run(now=NOW + timedelta(hours=1))) == 1


def test_rascunho_parado_ha_mais_de_uma_hora_vira_failed(fresh_db):
    async def draft(created):
        async with AsyncSession(engine) as s:
            p = ScheduledPost(product_name="x", channel_id="-100tec", niche="tecnologia", image_url="",
                              caption="", scheduled_time=created, created_at=created, status="draft")
            s.add(p)
            await s.commit()
            await s.refresh(p)
            return p.id

    old, recent = run(draft(NOW - timedelta(hours=2))), run(draft(NOW - timedelta(minutes=10)))
    run(SchedulerService(object()).expire_stale(NOW))

    async def status(pid):
        async with AsyncSession(engine) as s:
            return (await s.get(ScheduledPost, pid)).status

    assert run(status(old)) == "failed"
    assert run(status(recent)) == "draft"


def test_queda_de_rede_na_busca_entra_no_alerta_de_saude(fresh_db, sem_espera):
    agent, _ = _make_agent([NODE])

    def handler(request):
        raise httpx.ConnectError("sem rede", request=request)

    agent.shopee._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert run(agent.run(now=NOW)) == 0
    errors, last = run(marketplace_errors("shopee"))
    assert errors == 1 and "rede" in last


def test_post_rejeitado_nao_conta_para_o_cooldown(fresh_db):
    agent, _ = _make_agent([NODE])
    assert run(agent.run(now=NOW)) == 1
    run(op.reject_post(run(_posts())[0].id, "não"))
    assert run(_sent()) == []
    assert run(_make_agent([NODE])[0].run(now=NOW + timedelta(hours=1))) == 1


def test_post_publicado_conta_para_o_cooldown(fresh_db):
    agent, _ = _make_agent([NODE])
    assert run(agent.run(now=NOW)) == 1
    post = run(_posts())[0]
    run(SchedulerService(object())._finish(post.id, "published", 42, now=NOW))
    [sent] = run(_sent())
    assert (sent.item_id, sent.last_sent_price) == ("1001@grupo_tecnologia", post.price)  # produto + grupo
    assert sent.last_sent_at.replace(tzinfo=UTC) == NOW
    agent2, _ = _make_agent([NODE])
    assert run(agent2.run(now=NOW + timedelta(days=1))) == 0
    assert "cooldown" in agent2.last_skip_reason
