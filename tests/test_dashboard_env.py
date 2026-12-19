"""O dashboard sobe só com as variáveis que o docker-compose passa para ele.

Roda num subprocesso com o ambiente LIMPO (sem .env, sem tokens), na mesma
lista de variáveis do serviço "dashboard" do docker-compose.yml.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
# Meta e janela do "Estoque por grupo": as mesmas do agente.
TARGET_AND_WINDOW = (
    "TELEGRAM_TARGET_PER_GROUP_PER_DAY", "MAX_POSTS_PER_CHANNEL_PER_DAY", "TIMEZONE",
    "PUBLISH_START_HOUR", "PUBLISH_END_HOUR",
)
DASHBOARD_VARS = {
    "DATABASE_URL", "DASHBOARD_USER", "DASHBOARD_PASSWORD", "TELEGRAM_CHANNELS",
    "HEARTBEAT_PATH", "SHOPEE_ERROR_ALERT_THRESHOLD", "ML_ERROR_ALERT_THRESHOLD",
    "COUPONS_ENABLED", "COUPONS_DIR", "WHATSAPP_MODE", "WHATSAPP_GROUPS", *TARGET_AND_WINDOW,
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
page = c.get("/", auth=("admin", "senha-teste"))
print(c.get("/health").status_code, c.get("/").status_code, page.status_code,
      c.get("/api/problems", auth=("admin", "senha-teste")).status_code, int("0 / 50" in page.text))
"""


def test_compose_passa_so_as_variaveis_do_dashboard():
    dash = COMPOSE["services"]["dashboard"]
    assert "env_file" not in dash
    assert set(dash["environment"]) == DASHBOARD_VARS


def _interpolate(value: str, env: dict[str, str]) -> str:
    """``${VAR:-padrão}`` do compose, com o padrão aninhado (vazio conta como ausente)."""
    match = re.fullmatch(r"\$\{(\w+):-(.*)\}", value)
    if not match:
        return value
    name, default = match.groups()
    return env.get(name) or _interpolate(default, env)


@pytest.mark.parametrize("user_env", [
    {},
    {"PUBLISH_START_HOUR": "6", "PUBLISH_END_HOUR": "22"},
    {"POSTING_HOURS_START": "7", "POSTING_HOURS_END": "21"},  # nome antigo
    {"PUBLISH_START_HOUR": "6", "POSTING_HOURS_START": "7", "POSTING_HOURS_END": "2", "TIMEZONE": "America/Manaus",
     "TELEGRAM_TARGET_PER_GROUP_PER_DAY": "50", "MAX_POSTS_PER_CHANNEL_PER_DAY": "80"},
])
def test_dashboard_le_a_meta_e_a_janela_do_agente(user_env, monkeypatch):
    """Com o mesmo .env, o dashboard (só o environment do compose) e o agente (o .env inteiro) leem igual."""
    from config.settings import Settings

    def read(env: dict[str, str]) -> tuple:
        for name in (*TARGET_AND_WINDOW, "POSTING_HOURS_START", "POSTING_HOURS_END"):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        s = Settings(_env_file=None)
        return (s.telegram_target_per_group_per_day, s.max_posts_per_channel_per_day, s.timezone,
                s.posting_hours_start, s.posting_hours_end)

    environment = COMPOSE["services"]["dashboard"]["environment"]
    dashboard = {name: _interpolate(environment[name], user_env) for name in TARGET_AND_WINDOW}
    assert read(dashboard) == read(user_env)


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
        "TELEGRAM_TARGET_PER_GROUP_PER_DAY": "50",
        "MAX_POSTS_PER_CHANNEL_PER_DAY": "80",
        "TIMEZONE": "America/Sao_Paulo",
        "PUBLISH_START_HOUR": "8",
        "PUBLISH_END_HOUR": "23",
    }
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr[-2000:]
    # A tabela "Estoque por grupo" mostra a meta do .env (50, até o teto de 80).
    assert out.stdout.split()[-5:] == ["200", "401", "200", "200", "1"]
