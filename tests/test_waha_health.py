"""Saúde, get_stats e dashboard do envio aos grupos do WhatsApp; fim do Baileys. Só mocks."""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

import core.agent as agent_mod
import core.operator as op
from config.settings import Settings, settings
from core import wa_state
from core.health import problems, whatsapp_problems
from tests.test_waha_group import NOW, PET, TEC, add, waha  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parent.parent
DAY = timedelta(hours=24)


def run(coro):
    return asyncio.run(coro)


def found():
    return run(whatsapp_problems(NOW))


def published(channel=PET, ago=timedelta(hours=1), **kw):
    at = NOW - ago
    return add(channel, status="published", when=at, sending_at=at, posted_at=at, **kw)


# --- saúde ---

def test_sem_problemas(waha):  # noqa: F811
    run(wa_state.record_session("WORKING", NOW))
    published()
    add()
    assert found() == []


def test_ainda_sem_nenhuma_consulta_nao_alerta(waha):  # noqa: F811
    assert found() == []


@pytest.mark.parametrize("status", ["SCAN_QR_CODE", "FAILED", "erro (sem_conexao)"])
def test_sessao_caida(waha, status):  # noqa: F811
    run(wa_state.record_session(status, NOW))
    assert len(found()) == 1 and status in found()[0]


def test_kill_switch_ligado(waha):  # noqa: F811
    run(wa_state.set_kill("3 erros seguidos", by="agente", now=NOW))
    published(ago=DAY * 3)
    add()
    # Um alerta só: a fila parada é consequência do kill switch.
    assert len(found()) == 1 and "3 erros seguidos" in found()[0] and "/wa_on" in found()[0]


def test_fila_parada_ha_mais_de_24h(waha):  # noqa: F811
    published(ago=DAY + timedelta(minutes=1))
    assert found() == []  # sem fila, não há o que enviar
    add()
    assert len(found()) == 1 and "24h" in found()[0] and "1 post(s)" in found()[0]


def test_grupo_novo_que_nunca_enviou_espera_24h(waha):  # noqa: F811
    add(when=NOW - timedelta(hours=2))
    assert found() == []
    add(status="expired", when=NOW - timedelta(hours=30))
    assert len(found()) == 1


def test_so_alerta_no_modo_waha(waha, monkeypatch):  # noqa: F811
    run(wa_state.set_kill("x", by="admin"))
    run(wa_state.record_session("FAILED", NOW))
    assert any("WhatsApp" in p for p in run(problems(NOW)))
    monkeypatch.setattr(settings, "whatsapp_mode", "fila")
    assert not any("WhatsApp" in p for p in run(problems(NOW)))


# --- get_stats ---

def test_get_stats_traz_enviados_por_grupo_e_kill_switch(waha):  # noqa: F811
    published(PET)
    published(PET)
    published(TEC)
    published(PET, ago=timedelta(hours=25))  # fora da janela
    add(PET, status="unknown", sending_at=NOW)  # não é sucesso
    published("wa:pet")  # fila assistida
    stats = run(op.get_stats(NOW))
    assert stats["whatsapp_sent_last_24h_by_group"] == {"grupo_pet": 2, "grupo_tecnologia": 1}
    assert stats["whatsapp_kill_switch"] == {"on": False, "reason": None, "since": None}
    run(wa_state.set_kill("teste", by="admin", now=NOW))
    assert run(op.get_stats(NOW))["whatsapp_kill_switch"] == {
        "on": True, "reason": "teste", "since": NOW.isoformat(),
    }


def test_dashboard_mostra_o_nicho_no_lugar_do_id_do_grupo(waha):  # noqa: F811
    from dashboard.app import _channel_names

    assert _channel_names()[PET] == "wa:grupo_pet"


# --- imagem do Hermes ---

def test_imagem_do_hermes_tem_tudo_o_que_o_mcp_importa(tmp_path):
    """O hermes/Dockerfile copia arquivo por arquivo: import novo sem COPY quebra a imagem."""
    dockerfile = (ROOT / "hermes" / "Dockerfile").read_text(encoding="utf-8")
    for line in re.findall(r"^COPY (?!requirements)(.+)$", dockerfile, re.M):
        *sources, target = line.split()
        for source in sources:
            src = ROOT / source
            if src.is_dir():
                shutil.copytree(src, tmp_path / target, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                (tmp_path / target).mkdir(parents=True, exist_ok=True)
                shutil.copy(src, tmp_path / target)
    env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "HOME")}
    env["DATABASE_URL"] = f"sqlite+aiosqlite:///{(tmp_path / 'check.db').as_posix()}"
    out = subprocess.run(
        [sys.executable, "-c", "import mcp_server.server, scripts.health_check, scripts.report"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]


# --- fim do Baileys ---

@pytest.mark.parametrize("value, warns", [("true", True), ("1", True), ("false", False), ("", False), ("sim", False)])
def test_env_antigo_com_whatsapp_auto_so_avisa(waha, monkeypatch, caplog_loguru, value, warns):  # noqa: F811
    monkeypatch.setenv("WHATSAPP_AUTO", value)
    loaded = Settings(_env_file=None, openrouter_api_key="x", telegram_bot_token="y")
    monkeypatch.setattr(settings, "whatsapp_auto", loaded.whatsapp_auto)
    monkeypatch.setattr(settings, "whatsapp_mode", "fila")
    monkeypatch.setattr(settings, "whatsapp_enabled", False)
    agent = agent_mod.MarketingAgent()
    run(agent.aclose())
    assert ("WHATSAPP_AUTO foi descontinuada" in caplog_loguru.text) is warns


def test_nada_do_baileys_no_compose_nem_no_ci():
    for name in ("docker-compose.yml", ".github/workflows/ci.yml", "Dockerfile", ".env.example"):
        content = (ROOT / name).read_text(encoding="utf-8")
        for old in ("whatsapp_sender", "wa_exchange", "wa_auth", "WA_DIR", "WHATSAPP_AUTO", "WHATSAPP_TARGET_JID"):
            assert old not in content, (name, old)
