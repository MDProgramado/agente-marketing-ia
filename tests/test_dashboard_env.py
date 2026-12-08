"""O dashboard sobe só com as variáveis que o docker-compose passa para ele.

Roda num subprocesso com o ambiente LIMPO (sem .env, sem tokens), na mesma
lista de variáveis do serviço "dashboard" do docker-compose.yml.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_VARS = {
    "DATABASE_URL", "DASHBOARD_USER", "DASHBOARD_PASSWORD", "TELEGRAM_CHANNELS",
    "HEARTBEAT_PATH", "SHOPEE_ERROR_ALERT_THRESHOLD", "ML_ERROR_ALERT_THRESHOLD",
    "COUPONS_ENABLED", "COUPONS_DIR", "WHATSAPP_MODE", "WHATSAPP_GROUPS",
}

SCRIPT = """
import asyncio
from fastapi.testclient import TestClient
from config.settings import engine, settings
from models.migrations import run_migrations

async def prep():
    async with engine.begin() as conn:
        await conn.run_sync(run_migrations)
asyncio.run(prep())

assert not settings.openrouter_api_key and not settings.telegram_bot_token and not settings.shopee_api_secret
from dashboard.app import app
c = TestClient(app)
print(c.get("/health").status_code, c.get("/").status_code,
      c.get("/", auth=("admin", "senha-teste")).status_code,
      c.get("/api/problems", auth=("admin", "senha-teste")).status_code)
"""


def test_compose_passa_so_as_variaveis_do_dashboard():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    dash = compose["services"]["dashboard"]
    assert "env_file" not in dash
    assert set(dash["environment"]) == DASHBOARD_VARS


def test_dashboard_sobe_com_o_conjunto_minimo(tmp_path):
    base = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "HOME")}
    env = {
        **base,
        "PYTHONPATH": str(ROOT),
        "DATABASE_URL": f"sqlite+aiosqlite:///{(tmp_path / 'd.db').as_posix()}",
        "DASHBOARD_USER": "admin",
        "DASHBOARD_PASSWORD": "senha-teste",
        "TELEGRAM_CHANNELS": '{"pet": "-100pet"}',
        "HEARTBEAT_PATH": "",
        "SHOPEE_ERROR_ALERT_THRESHOLD": "3",
        "ML_ERROR_ALERT_THRESHOLD": "3",
        "WHATSAPP_MODE": "waha",
        "WHATSAPP_GROUPS": "",
    }
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-4:] == ["200", "401", "200", "200"]
