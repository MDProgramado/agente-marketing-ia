"""scripts/report.py: relatório por nicho, só leitura. Sem rede."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import engine, settings
from models.db import ProductPerformance, ScheduledPost, WhatsAppBatch
from scripts import report

NOW = datetime(2026, 11, 27, 15, 0, tzinfo=UTC)  # 12:00 em São Paulo


def run(coro):
    return asyncio.run(coro)


async def _add(*rows):
    async with AsyncSession(engine) as s:
        s.add_all(rows)
        await s.commit()


def _post(niche, hours_ago, pid):
    when = NOW - timedelta(hours=hours_ago)
    return ScheduledPost(id=pid, product_name=f"P{pid}", channel_id=f"-100{niche}", niche=niche, image_url="",
                         caption="", scheduled_time=when, created_at=when, status="published", posted_at=when)


def _perf(niche, hours_ago, pid, orders, done=0.0, pending=0.0, name=None):
    return ProductPerformance(post_id=pid, product_name=name or f"P{pid}", source_url="", niche=niche,
                              posted_at=NOW - timedelta(hours=hours_ago), orders=orders,
                              commission_earned=done, commission_pending=pending)


def _report(days=1):
    with report.connect_readonly() as conn:
        return report.build_report(conn, days, now=NOW)


def test_relatorio_por_nicho_com_periodo_anterior(fresh_db):
    run(_add(_post("pet", 3, 1), _post("pet", 5, 2), _post("tecnologia", 2, 3), _post("pet", 30, 4),
             _perf("pet", 3, 1, 2, done=4.0, pending=1.0, name="Ração Premium"), _perf("pet", 5, 2, 0),
             _perf("tecnologia", 2, 3, 1, pending=3.0), _perf("pet", 30, 4, 1, done=2.0),
             WhatsAppBatch(niche="pet", slot="x", status="posted", posted_at=NOW - timedelta(hours=1))))
    r = _report()
    pet = next(n for n in r["nichos"] if n["nicho"] == "pet")
    assert (pet["publicados"], pet["pedidos"], pet["comissao_concluida"], pet["comissao_pendente"]) == (2, 2, 4.0, 1.0)
    assert pet["comissao_por_post"] == 2.5
    assert pet["top_produtos"][0] == {"nome": "Ração Premium", "pedidos": 2, "comissao": 5.0}
    assert pet["horas_que_venderam"] == [{"hora_local": 9, "posts": 1, "pedidos": 2}]
    assert pet["anterior"]["publicados"] == 1 and pet["anterior"]["pedidos"] == 1
    assert r["total"]["publicados"] == 3 and r["total"]["pedidos"] == 3
    assert r["whatsapp_lotes_postados"] == 1
    assert r["nichos"][0]["nicho"] == "pet"  # ordenado por comissão
    json.dumps(r)  # serializável


def test_conexao_e_somente_leitura(fresh_db):
    with report.connect_readonly() as conn, pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM scheduled_posts")


def test_periodo_vazio_nao_acorda_o_llm(fresh_db, capsys, monkeypatch):
    run(_add(_post("pet", 100, 1)))
    assert report.main(["--days", "1", "--skip-if-empty"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert json.loads(out[-1]) == {"wakeAgent": False}


def test_nao_le_outro_banco_que_nao_seja_sqlite(monkeypatch):
    monkeypatch.setattr(settings, "database_url", "postgresql+asyncpg://u@h/db")
    with pytest.raises(SystemExit):
        report.connect_readonly()
