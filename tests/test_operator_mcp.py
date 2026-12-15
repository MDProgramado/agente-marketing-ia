"""Operador (core/operator.py), servidor MCP e saúde. Sem rede."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
import core.operator as op
from config.settings import engine
from core.health import problems, record_marketplace_result
from core.scheduler import SchedulerService
from mcp_server.server import TOOLS, server
from models.db import AuditLog, Coupon, ScheduledPost

NOW = datetime(2026, 11, 27, 15, 0, tzinfo=UTC)  # 12:00 em São Paulo


def run(coro):
    return asyncio.run(coro)


async def _post(status="awaiting_approval", channel="-100pet", niche="pet", **kw):
    async with AsyncSession(engine) as s:
        data = {
            "product_name": f"P {status}",
            "channel_id": channel,
            "niche": niche,
            "image_url": "https://i",
            "caption": "c",
            "scheduled_time": NOW,
            "created_at": NOW,
            "status": status,
        }
        data.update(kw)
        p = ScheduledPost(**data)
        s.add(p)
        await s.commit()
        await s.refresh(p)
        return p.id


async def _status(pid):
    async with AsyncSession(engine) as s:
        return (await s.get(ScheduledPost, pid)).status


async def _audit():
    async with AsyncSession(engine) as s:
        return [(a.tool, a.ok) for a in (await s.execute(select(AuditLog).order_by(AuditLog.id))).scalars()]


# --- servidor ---

def test_servidor_expoe_somente_as_seis_ferramentas():
    tools = run(server.list_tools())
    assert sorted(t.name for t in tools) == sorted(TOOLS)
    assert len(tools) == 6
    list_tool = next(t for t in tools if t.name == "list_pending_posts")
    schema = list_tool.inputSchema if hasattr(list_tool, "inputSchema") else list_tool.input_schema
    assert "include_caption" not in str(schema)


def test_list_pending_posts_do_mcp_nao_traz_caption(fresh_db):
    run(_post(caption="<b>Oferta</b>"))
    result = run(server.call_tool("list_pending_posts", {"limit": 10}))
    assert not getattr(result, "is_error", False)
    structured = result.structuredContent if hasattr(result, "structuredContent") else result.structured_content
    items = structured["result"] if isinstance(structured, dict) and "result" in structured else structured
    assert items and all("caption" not in item for item in items)


def test_chamada_pelo_servidor_grava_auditoria(fresh_db):
    pid = run(_post())
    result = run(server.call_tool("approve_post", {"post_id": pid}))
    assert not getattr(result, "is_error", False)
    assert run(_status(pid)) == "pending"
    assert run(_audit()) == [("approve_post", True)]


def test_erro_de_validacao_vira_erro_da_ferramenta_e_fica_auditado(fresh_db):
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="não existe"):
        run(server.call_tool("approve_post", {"post_id": 999}))
    assert run(_audit()) == [("approve_post", False)]


# --- aprovação ---

def test_approve_e_reject(fresh_db):
    a, b, c = run(_post()), run(_post()), run(_post(status="published"))
    assert run(op.approve_post(a)) == {"id": a, "status": "pending"}
    assert run(op.reject_post(b, "foto ruim")) == {"id": b, "status": "rejected"}
    with pytest.raises(op.OperatorError, match="não está aguardando"):
        run(op.approve_post(a))
    with pytest.raises(op.OperatorError, match="não pode ser rejeitado"):
        run(op.reject_post(c))
    for bad in (0, -1, "1", True, 1.5):
        with pytest.raises(op.OperatorError, match="inteiro positivo"):
            run(op.approve_post(bad))
    with pytest.raises(op.OperatorError, match="reason"):
        run(op.reject_post(a, "x" * 201))


def test_get_post(fresh_db):
    pid = run(_post(caption="<b>Oferta</b> &amp; top", price=9.9, coupon_code="CUPOM10",
                    affiliate_link="https://s.shopee.com.br/a1"))
    post = run(op.get_post(pid))
    assert post["id"] == pid
    assert post["caption"] == "<b>Oferta</b> &amp; top"
    assert post["status"] == "awaiting_approval"
    assert post["niche"] == "pet"
    assert post["price"] == 9.9
    assert post["coupon"] == "CUPOM10"
    assert post["link"] == "https://s.shopee.com.br/a1"
    assert post["deal_kind"] == "regular"
    with pytest.raises(op.OperatorError, match="não existe"):
        run(op.get_post(999))
    for bad in (0, -1, "1", True):
        with pytest.raises(op.OperatorError, match="inteiro positivo"):
            run(op.get_post(bad))


def test_post_aguardando_aprovacao_nao_e_publicado(fresh_db):
    pid = run(_post(channel="-100tec", niche="tecnologia"))

    class Tg:
        sent = []

        async def send_photo(self, *a):
            self.sent.append(a)
            return 1

    tg = Tg()
    run(SchedulerService(tg).process_pending_posts(NOW))
    assert tg.sent == []
    run(op.approve_post(pid, now=NOW))
    run(SchedulerService(tg).process_pending_posts(NOW))
    assert len(tg.sent) == 1


def test_agente_com_require_approval_cria_post_aguardando(fresh_db, monkeypatch):
    from tests.test_agent_dry_run import NODE, _all, _make_agent

    monkeypatch.setattr(agent_mod.settings, "require_approval", True)
    agent, _ = _make_agent([NODE])
    assert run(agent.run()) == 1
    assert [p.status for p in run(_all(ScheduledPost))] == ["awaiting_approval"]


def test_list_pending_posts(fresh_db):
    run(_post())
    run(_post(status="pending"))
    run(_post(status="published"))
    run(_post(status="wa_queued"))
    posts = run(op.list_pending_posts(10))
    assert sorted(p["status"] for p in posts) == ["awaiting_approval", "pending"]
    assert all("caption" not in p for p in posts)
    posts_with_caption = run(op.list_pending_posts(10, include_caption=True))
    assert all("caption" in p for p in posts_with_caption)
    for bad in (0, 101, "5"):
        with pytest.raises(op.OperatorError):
            run(op.list_pending_posts(bad))
    with pytest.raises(op.OperatorError, match="include_caption"):
        run(op.list_pending_posts(10, include_caption="sim"))


# --- cupom ---

def test_add_coupon_valida_e_grava(fresh_db):
    future = (datetime.now(UTC) + timedelta(days=2)).isoformat()
    out = run(op.add_coupon("fone10", future, niche="pet", min_value=50))
    assert out["code"] == "FONE10" and out["niche"] == "grupo_pet"  # "pet" vale como o grupo

    async def coupons():
        async with AsyncSession(engine) as s:
            return (await s.execute(select(Coupon))).scalars().all()

    assert len(run(coupons())) == 1
    cases = [
        (("x", future), "código"),
        (("FONE10", "amanhã"), "ISO 8601"),
        (("FONE10", "2030-01-01T10:00:00"), "fuso"),
        (("FONE10", "2020-01-01T10:00:00+00:00"), "futuro"),
        (("FONE10", future, "jardim"), "grupo desconhecido"),
        (("FONE10", future, None, "1; DROP TABLE"), "item_id"),
        (("FONE10", future, None, None, -5), "min_value"),
    ]
    for args, msg in cases:
        with pytest.raises(op.OperatorError, match=msg):
            run(op.add_coupon(*args))


# --- pausa ---

def test_pause_channel_bloqueia_publicacao_e_retoma(fresh_db):
    run(_post(status="pending", channel="-100tec", niche="tecnologia"))

    class Tg:
        sent = 0

        async def send_photo(self, *a):
            Tg.sent += 1
            return 1

    run(op.pause_channel("tecnologia", 2, "revisão", now=NOW))
    run(SchedulerService(Tg()).process_pending_posts(NOW + timedelta(minutes=30)))
    assert Tg.sent == 0
    run(op.pause_channel("tecnologia", 0, now=NOW))
    run(SchedulerService(Tg()).process_pending_posts(NOW + timedelta(minutes=31)))
    assert Tg.sent == 1


def test_pause_channel_valida(fresh_db):
    with pytest.raises(op.OperatorError, match="sem canal"):
        run(op.pause_channel("jardim", 1))
    for bad in (-1, 721, "2", True):
        with pytest.raises(op.OperatorError, match="hours"):
            run(op.pause_channel("pet", bad))


# --- stats e saúde ---

def test_get_stats_sem_segredos(fresh_db):
    run(_post())
    stats = run(op.get_stats(NOW))
    assert stats["awaiting_approval"] == 1
    dumped = json.dumps(stats, default=str)
    from config.settings import settings

    for secret in (settings.telegram_bot_token, settings.shopee_api_secret, settings.openrouter_api_key,
                   settings.dashboard_password):
        if secret:
            assert secret not in dumped


def test_problemas_zero_posts_e_erros_seguidos_da_shopee(fresh_db):
    assert any("Nenhum post" in p for p in run(problems(NOW)))
    for _ in range(3):
        run(record_marketplace_result("shopee", ok=False, error="System Error"))
    assert any("3 erros seguidos" in p for p in run(problems(NOW)))
    run(record_marketplace_result("shopee", ok=True))
    assert not any("erros seguidos" in p for p in run(problems(NOW)))


def test_sem_problemas_quando_publicou(fresh_db):
    run(_post(status="published", channel="-100tec", posted_at=NOW - timedelta(hours=1)))
    assert run(problems(NOW)) == []


def test_agente_conta_erros_da_shopee(fresh_db):
    from services.shopee import ShopeeAPIError
    from tests.test_agent_dry_run import _make_agent

    agent, _ = _make_agent([])

    async def boom(keyword, limit=20):
        raise ShopeeAPIError("fora do ar", code=10000)

    agent.shopee.search_products = boom
    for _ in range(3):
        run(agent.run())
    assert any("erros seguidos" in p for p in run(problems(NOW)))


def test_health_check_script_imprime_so_com_problema(fresh_db, capsys):
    from scripts import health_check

    run(_post(status="published", channel="-100tec", posted_at=datetime.now(UTC) - timedelta(hours=1)))
    assert run(health_check.main()) == 0
    assert capsys.readouterr().out == ""
    for _ in range(3):
        run(record_marketplace_result("shopee", ok=False, error="x"))
    run(health_check.main())
    assert "erros seguidos" in capsys.readouterr().out


def test_dashboard_problems_exige_auth_e_e_texto(fresh_db):
    from fastapi.testclient import TestClient

    from dashboard.app import app

    client = TestClient(app)
    assert client.get("/api/problems").status_code == 401
    r = client.get("/api/problems", auth=("admin", "senha-de-teste"))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert "Nenhum post" in r.text


# --- stdio de verdade (cliente oficial do SDK) ---

def test_servidor_responde_por_stdio(tmp_path):
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    root = Path(__file__).resolve().parent.parent
    env = {
        **{k: v for k, v in os.environ.items() if k in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "HOME", "USERPROFILE")},
        "DATABASE_URL": f"sqlite+aiosqlite:///{(tmp_path / 'mcp.db').as_posix()}",
        "TELEGRAM_CHANNELS": '{"pet": "-100pet"}',
        "PYTHONPATH": str(root),
    }

    async def session_run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], env=env, cwd=str(root))
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = sorted(t.name for t in tools.tools)
            stats = await session.call_tool("get_stats", {})
            bad = await session.call_tool("approve_post", {"post_id": 999})
            return names, stats, bad

    names, stats, bad = asyncio.run(asyncio.wait_for(session_run(), timeout=60))
    assert names == sorted(TOOLS)
    assert not getattr(stats, "is_error", False)
    assert getattr(bad, "is_error", False)
    assert "não existe" in str(bad.content)
