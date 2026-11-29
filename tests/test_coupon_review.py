"""Cupom vindo do Hermes (MCP) passa por revisão do admin antes de ir ao público."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.operator as op
from config.settings import engine
from core.admin_bot import AdminBot
from models.db import Coupon, ScheduledPost
from models.migrations import run_migrations
from services.coupons import add_coupon, find_coupon
from tests.test_whatsapp_queue import ADMIN, FakeTelegram, _update

FUTURE = (datetime.now(UTC) + timedelta(days=3)).isoformat()


def run(coro):
    return asyncio.run(coro)


async def _coupons():
    async with AsyncSession(engine) as s:
        return {c.code: c.status for c in (await s.execute(select(Coupon))).scalars()}


def _offer(source="shopee"):
    from models.offer import Offer

    return Offer(source=source, item_id="1001", title="x", image=None, link_product=None, price_now=80.0)


def test_cupom_do_mcp_fica_pendente_de_revisao(fresh_db):
    out = run(op.add_coupon("HERMES10", FUTURE, niche="pet"))
    assert out["status"] == "pending_review"
    assert run(_coupons()) == {"HERMES10": "pending_review"}
    assert run(find_coupon(_offer(), "pet")) is None


def test_cupom_pendente_nunca_aparece_num_post(fresh_db):
    from tests.test_agent_dry_run import NODE, _all, _make_agent

    for niche in ("tecnologia", "pet"):
        run(op.add_coupon(f"PEND{niche[:3].upper()}", FUTURE, niche=niche))
    agent, _ = _make_agent([NODE])
    assert run(agent.run()) == 1
    post = run(_all(ScheduledPost))[0]
    assert post.coupon_code is None and "🎟️" not in post.caption


def test_cupom_cadastrado_direto_continua_ativo(fresh_db):
    run(add_coupon("DIRETO10", datetime.now(UTC) + timedelta(days=1)))
    assert run(_coupons()) == {"DIRETO10": "active"}
    assert run(find_coupon(_offer(), None)).code == "DIRETO10"


def test_admin_aprova_e_rejeita_pelo_bot(fresh_db):
    a = run(op.add_coupon("APROVA10", FUTURE))["id"]
    b = run(op.add_coupon("REJEITA10", FUTURE))["id"]
    bot = AdminBot(FakeTelegram(), ADMIN)
    listing = run(bot.handle_update(_update("/cupons")))
    assert "APROVA10" in listing and "REJEITA10" in listing
    assert "aprovado" in run(bot.handle_update(_update(f"/cupom_ok {a}")))
    assert "rejeitado" in run(bot.handle_update(_update(f"/cupom_no {b}")))
    assert run(_coupons()) == {"APROVA10": "active", "REJEITA10": "rejected"}
    assert run(find_coupon(_offer(), None)).code == "APROVA10"
    assert "Nenhum cupom" in run(bot.handle_update(_update("/cupons")))


def test_comandos_de_cupom_validam_e_so_aceitam_o_admin(fresh_db):
    cid = run(op.add_coupon("OUTRO10", FUTURE))["id"]
    bot = AdminBot(FakeTelegram(), ADMIN)
    assert run(bot.handle_update(_update(f"/cupom_ok {cid}", chat="999"))) is None
    assert run(_coupons()) == {"OUTRO10": "pending_review"}
    assert "Uso:" in run(bot.handle_update(_update("/cupom_ok abc")))
    assert "não existe" in run(bot.handle_update(_update("/cupom_ok 999")))
    run(bot.handle_update(_update(f"/cupom_ok {cid}")))
    assert "não está pendente" in run(bot.handle_update(_update(f"/cupom_ok {cid}")))


@pytest.mark.parametrize("source", ["shopee", "mercadolivre", "amazon"])
def test_add_coupon_do_operador_aceita_as_fontes_validas(fresh_db, source):
    assert run(op.add_coupon("FONTE10", FUTURE, source=source))["source"] == source


def test_add_coupon_do_operador_recusa_fonte_invalida(fresh_db):
    for bad in ("aliexpress", "ml", "", None):
        with pytest.raises(op.OperatorError, match="source"):
            run(op.add_coupon("FONTE10", FUTURE, source=bad))


def test_servidor_mcp_expoe_source_no_add_coupon(fresh_db):
    from mcp_server.server import server

    tool = next(t for t in run(server.list_tools()) if t.name == "add_coupon")
    assert "source" in tool.input_schema["properties"]
    assert "revis" in (tool.description or "").lower()


def test_migracao_marca_cupons_existentes_como_ativos(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'c.db').as_posix()}")
    try:
        with eng.begin() as conn:
            run_migrations(conn)
            conn.execute(text(
                "INSERT INTO coupon (source, code, description, valid_until, active, created_at, status)"
                " VALUES ('shopee', 'VELHO10', '', '2030-01-01 00:00:00', 1, '2026-01-01 00:00:00', 'active')"
            ))
        # Simula banco anterior à coluna status: remove e roda a migração de novo.
        with eng.begin() as conn:
            conn.execute(text("DROP INDEX IF EXISTS ix_coupon_status"))
            conn.execute(text("ALTER TABLE coupon DROP COLUMN status"))
            conn.execute(text("DELETE FROM schema_version WHERE version >= 9"))
        for _ in range(2):
            with eng.begin() as conn:
                run_migrations(conn)
        with eng.connect() as conn:
            assert "status" in {c["name"] for c in inspect(conn).get_columns("coupon")}
            assert conn.execute(text("SELECT status FROM coupon WHERE code = 'VELHO10'")).scalar() == "active"
    finally:
        eng.dispose()
