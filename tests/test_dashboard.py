"""Dashboard: autenticação, escape de HTML e métricas por nicho/canal."""
from __future__ import annotations

import asyncio
import base64
from datetime import UTC, datetime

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
