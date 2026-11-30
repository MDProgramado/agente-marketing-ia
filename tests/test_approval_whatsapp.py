"""REQUIRE_APPROVAL vale também para a fila do WhatsApp; prazos de aprovação. Sem rede."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
import core.operator as op
from config.settings import engine
from core.scheduler import SchedulerService
from models.db import ScheduledPost
from services.sinks.whatsapp_queue import WhatsAppQueueSink
from tests.test_whatsapp_queue import ADMIN, FakeTelegram


def run(coro):
    return asyncio.run(coro)


async def _by_destination() -> dict[str, ScheduledPost]:
    async with AsyncSession(engine) as s:
        rows = (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars().all()
    return {p.destination: p for p in rows}


def _agent_com_aprovacao(monkeypatch):
    from tests.test_agent_dry_run import NODE, _make_agent

    monkeypatch.setattr(agent_mod.settings, "require_approval", True)
    agent, _ = _make_agent([NODE])
    tg = FakeTelegram()
    agent.whatsapp = WhatsAppQueueSink(tg, ADMIN)
    return agent


def test_item_do_whatsapp_espera_a_aprovacao(fresh_db, monkeypatch):
    agent = _agent_com_aprovacao(monkeypatch)
    assert run(agent.run()) == 1
    posts = run(_by_destination())
    assert posts["telegram"].status == "awaiting_approval"
    assert posts["whatsapp"].status == "wa_held"
    assert posts["whatsapp"].parent_post_id == posts["telegram"].id


def test_aprovar_libera_o_item_do_whatsapp(fresh_db, monkeypatch):
    agent = _agent_com_aprovacao(monkeypatch)
    run(agent.run())
    tg_id = run(_by_destination())["telegram"].id
    run(op.approve_post(tg_id))
    posts = run(_by_destination())
    assert posts["telegram"].status == "pending"
    assert posts["whatsapp"].status == "wa_queued"


def test_rejeitar_rejeita_o_item_do_whatsapp(fresh_db, monkeypatch):
    agent = _agent_com_aprovacao(monkeypatch)
    run(agent.run())
    tg_id = run(_by_destination())["telegram"].id
    run(op.reject_post(tg_id, "não combina"))
    posts = run(_by_destination())
    assert posts["telegram"].status == "rejected"
    assert posts["whatsapp"].status == "rejected"


def test_sem_aprovacao_o_item_vai_direto_para_a_fila(fresh_db, monkeypatch):
    from tests.test_agent_dry_run import NODE, _make_agent

    monkeypatch.setattr(agent_mod.settings, "require_approval", False)
    agent, _ = _make_agent([NODE])
    agent.whatsapp = WhatsAppQueueSink(FakeTelegram(), ADMIN)
    run(agent.run())
    posts = run(_by_destination())
    assert posts["whatsapp"].status == "wa_queued"
    assert posts["whatsapp"].parent_post_id == posts["telegram"].id


async def _post(status: str, created: datetime, **kw) -> int:
    async with AsyncSession(engine) as s:
        p = ScheduledPost(product_name=f"P {status}", channel_id="-100pet", niche="pet", image_url="https://i",
                          caption="c", scheduled_time=created, created_at=created, status=status, **kw)
        s.add(p)
        await s.commit()
        await s.refresh(p)
        return p.id


async def _status(pid: int) -> str:
    async with AsyncSession(engine) as s:
        return (await s.get(ScheduledPost, pid)).status


def test_post_aprovado_tarde_nao_expira_na_hora(fresh_db):
    """O TTL da fila conta a partir da aprovação, não da criação."""
    now = datetime.now(UTC)
    pid = run(_post("awaiting_approval", now - timedelta(hours=30)))
    run(op.approve_post(pid))
    run(SchedulerService(FakeTelegram()).expire_stale(now))
    assert run(_status(pid)) == "pending"


def test_aprovacao_esquecida_expira_junto_com_o_item_do_whatsapp(fresh_db):
    now = datetime(2026, 11, 27, 15, 0, tzinfo=UTC)
    old = now - timedelta(hours=49)
    tg_id = run(_post("awaiting_approval", old))
    wa_id = run(_post("wa_held", old, destination="whatsapp", parent_post_id=tg_id))
    recent = run(_post("awaiting_approval", now - timedelta(hours=2)))
    run(SchedulerService(FakeTelegram()).expire_stale(now))
    assert run(_status(tg_id)) == "expired"
    assert run(_status(wa_id)) == "expired"
    assert run(_status(recent)) == "awaiting_approval"
