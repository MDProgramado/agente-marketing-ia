"""Dashboard: autenticação, escape de HTML e métricas por nicho/canal."""
from __future__ import annotations

import asyncio
import base64
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import engine
from dashboard.app import app
from models.db import ProductPerformance, ScheduledPost

client = TestClient(app)
AUTH = ("admin", "senha-de-teste")


def _seed():
    async def run():
        now = datetime.now(UTC)
        async with AsyncSession(engine) as s:
            s.add(ScheduledPost(
                product_name="<script>alert(1)</script>", niche="pet", channel_id="-100pet", price=10.0,
                affiliate_link="javascript:alert(1)", scheduled_time=now, status="published",
            ))
            s.add(ProductPerformance(post_id=1, product_name="A", source_url="https://s.shopee.com.br/a",
                                     niche="pet", channel_id="-100pet", posted_at=now, orders=2,
                                     commission_earned=3.5, commission_pending=0.75))
            s.add(ProductPerformance(post_id=2, product_name="B", source_url="https://s.shopee.com.br/b",
                                     niche="tecnologia", channel_id="-100tec", posted_at=now, orders=1,
                                     commission_earned=1.0))
            await s.commit()

    asyncio.run(run())


def test_health_e_publico(fresh_db):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_rotas_exigem_auth(fresh_db):
    for path in ("/", "/api/products", "/api/metrics"):
        assert client.get(path).status_code == 401
        assert client.get(path, auth=("admin", "errada")).status_code == 401
        assert client.get(path, auth=("outro", "senha-de-teste")).status_code == 401
        header = {"Authorization": "Basic " + base64.b64encode(b"admin:").decode()}
        assert client.get(path, headers=header).status_code == 401


def test_dashboard_com_auth_escapa_html_e_mostra_metricas(fresh_db):
    _seed()
    r = client.get("/", auth=AUTH)
    assert r.status_code == 200
    assert "<script>alert(1)</script>" not in r.text
    assert "&lt;script&gt;" in r.text
    assert 'href="javascript:' not in r.text
    assert "Comissão concluída" in r.text and "Comissão pendente" in r.text
    assert "R$ 4.50" in r.text  # concluída total
    assert "R$ 0.75" in r.text  # pendente total


def test_api_metrics_por_nicho_e_canal(fresh_db):
    _seed()
    data = client.get("/api/metrics", auth=AUTH).json()
    assert data["by_niche"][0] == {
        "key": "pet", "posts": 1, "clicks": 0, "orders": 2, "commission": 3.5, "commission_pending": 0.75,
    }
    assert {r["key"] for r in data["by_channel"]} == {"-100pet", "-100tec"}


def test_api_products(fresh_db):
    _seed()
    data = client.get("/api/products", auth=AUTH).json()
    assert {d["post_id"] for d in data} == {1, 2}


def test_respostas_tem_cabecalhos_de_seguranca(fresh_db):
    for r in (client.get("/health"), client.get("/")):
        assert r.headers["X-Frame-Options"] == "DENY"
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]


def test_dashboard_mostra_o_estoque_por_grupo(fresh_db, monkeypatch):
    from datetime import timedelta

    from config.settings import settings
    from models.db import StockCandidate

    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-100pet"})
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 30)
    monkeypatch.setattr(settings, "max_posts_per_channel_per_day", 80)

    async def seed():
        now = datetime.now(UTC)
        async with AsyncSession(engine) as s:
            for i in range(3):
                s.add(StockCandidate(source="shopee", item_id=str(i), group="grupo_pet", category="pet", offer="{}",
                                     score=90, expires_at=now + timedelta(hours=1)))
            s.add(StockCandidate(source="shopee", item_id="9", group="grupo_pet", category="pet", offer="{}",
                                 score=90, expires_at=now - timedelta(hours=1)))  # vencida: não conta
            await s.commit()

    asyncio.run(seed())
    r = client.get("/", auth=AUTH)
    assert r.status_code == 200
    assert "Estoque por grupo" in r.text and "Promo dos Pets" in r.text
    assert '<td class="num">3</td>' in r.text and "0 / 30" in r.text and "nunca" in r.text


@pytest.mark.parametrize(("now_local", "expected"), [
    # Janela 18–02 em São Paulo. A meia-noite contaria 3, 1 e 1.
    (datetime(2026, 12, 10, 23, 45), 2),  # 20:00 e 23:30 (17:00 é de antes da janela)
    (datetime(2026, 12, 11, 1, 0), 3),  # a janela que vira a noite soma 20:00, 23:30 e 00:30
    (datetime(2026, 12, 11, 10, 0), 0),  # fora da janela: a próxima começa às 18:00
])
def test_dashboard_e_get_stats_contam_o_mesmo_dia_do_agente(fresh_db, monkeypatch, now_local, expected):
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    from sqlmodel import Session

    from config.settings import settings
    from core import operator as op
    from core.stock import StockJob
    from dashboard.app import _stock_by_group, sync_engine

    tz = ZoneInfo("America/Sao_Paulo")
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-100pet"})
    monkeypatch.setattr(settings, "timezone", "America/Sao_Paulo")
    monkeypatch.setattr(settings, "posting_hours_start", 18)
    monkeypatch.setattr(settings, "posting_hours_end", 2)
    day = datetime(2026, 12, 10, tzinfo=tz)
    now = now_local.replace(tzinfo=tz).astimezone(UTC)
    sent = [at for h in (17, 20, 23.5, 24.5) if (at := day + timedelta(hours=h)) <= now]  # os que já saíram

    async def seed():
        async with AsyncSession(engine) as s:
            for i, at in enumerate(sent):
                s.add(ScheduledPost(product_name=f"P{i}", channel_id="-100pet", scheduled_time=at,
                                    status="published", sending_at=at.astimezone(UTC)))
            await s.commit()

    asyncio.run(seed())
    with Session(sync_engine) as session:
        row = _stock_by_group(session, now)[0]
    agent = asyncio.run(StockJob._today("-100pet", now))[0]
    hermes = asyncio.run(op.stock_by_group(now))["grupo_pet"]["published_today"]  # get_stats
    assert row["published"] == hermes == agent == expected
