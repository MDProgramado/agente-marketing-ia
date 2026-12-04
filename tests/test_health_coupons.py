"""Saúde dos cupons do ML: heartbeat do coupon_reader e arquivos em failed/. Sem rede."""
from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import engine, settings
from core.health import coupon_problems, problems
from models.db import ScheduledPost

NOW = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)


def beat(base, minutes_ago):
    path = base / "reader_heartbeat"
    path.write_text("x", encoding="utf-8")
    ts = (NOW - timedelta(minutes=minutes_ago)).timestamp()
    os.utime(path, (ts, ts))


def enable(monkeypatch, base, enabled=True):
    monkeypatch.setattr(settings, "coupons_enabled", enabled)
    monkeypatch.setattr(settings, "coupons_dir", str(base))


def test_heartbeat_recente_sem_alerta(tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path)
    beat(tmp_path, 14)
    assert coupon_problems(NOW) == []


def test_heartbeat_velho_alerta(tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path)
    beat(tmp_path, 40)
    found = coupon_problems(NOW)
    assert len(found) == 1
    assert "coupon_reader sem heartbeat há 40 min" in found[0]
    assert "docs/CUPONS.md" in found[0]


def test_sem_heartbeat_alerta(tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path)
    assert "nunca gravou o heartbeat" in coupon_problems(NOW)[0]


def test_desligado_nao_olha_heartbeat(tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path, enabled=False)
    assert coupon_problems(NOW) == []


def test_arquivos_em_failed_alertam(tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path)
    beat(tmp_path, 1)
    (tmp_path / "failed").mkdir()
    (tmp_path / "failed" / "10.json").write_text("{", encoding="utf-8")
    (tmp_path / "failed" / "11.json").write_text("{", encoding="utf-8")
    found = coupon_problems(NOW)
    assert len(found) == 1 and "2 mensagem(ns) do canal em failed/" in found[0]


def test_failed_vazio_sem_alerta(tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path)
    beat(tmp_path, 1)
    (tmp_path / "failed").mkdir()
    assert coupon_problems(NOW) == []


def test_entra_na_lista_de_problemas(fresh_db, tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path)
    beat(tmp_path, 60)

    async def add_published():
        async with AsyncSession(engine) as s:
            s.add(ScheduledPost(product_name="P", channel_id="-100tec", niche="tecnologia", image_url="",
                                caption="", scheduled_time=NOW, created_at=NOW, status="published",
                                posted_at=NOW - timedelta(hours=1)))
            await s.commit()

    asyncio.run(add_published())
    found = asyncio.run(problems(NOW))
    assert any("coupon_reader sem heartbeat" in p for p in found)
