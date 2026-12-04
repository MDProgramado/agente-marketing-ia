"""Isolamento do coupon_reader no docker-compose.yml.

O agente NUNCA guarda a sessão do Telegram; o leitor NUNCA acessa o banco nem
o token do bot. Os dois só compartilham o volume ``coupons``.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]


def _env_files(service: dict) -> list[str]:
    files = service.get("env_file") or []
    files = [files] if isinstance(files, str | dict) else files
    return [f["path"] if isinstance(f, dict) else f for f in files]


def test_leitor_so_no_perfil_coupons_e_so_com_o_env_dele():
    reader = SERVICES["coupon_reader"]
    assert reader["profiles"] == ["coupons"]
    assert reader["build"] == "./coupon_reader"
    assert _env_files(reader) == [".env.coupons"]
    assert set(reader["environment"]) == {"COUPONS_DIR"}
    assert reader["restart"] == "unless-stopped"
    assert "reader_heartbeat" in " ".join(reader["healthcheck"]["test"])


def test_leitor_sem_banco_e_agente_sem_variaveis_do_telegram():
    reader, agent = SERVICES["coupon_reader"], SERVICES["agent"]
    assert reader["volumes"] == ["coupons:/data/coupons"]
    assert "coupons:/app/data/coupons" in agent["volumes"]
    assert agent["environment"]["COUPONS_DIR"] == "/app/data/coupons"
    assert ".env.coupons" not in _env_files(agent)
    for name, service in SERVICES.items():
        if name != "coupon_reader":
            assert ".env.coupons" not in _env_files(service), name
            assert not any(str(k).startswith("TG_") for k in service.get("environment") or {}), name
    assert "coupons" in COMPOSE["volumes"]


def test_dashboard_e_hermes_veem_o_volume_so_para_leitura():
    assert "coupons:/app/data/coupons:ro" in SERVICES["dashboard"]["volumes"]
    assert "coupons:/app/data/coupons:ro" in SERVICES["hermes"]["volumes"]
    for name in ("dashboard", "hermes"):
        env = SERVICES[name]["environment"]
        assert env["COUPONS_ENABLED"] == "${COUPONS_ENABLED:-false}", name
        assert env["COUPONS_DIR"] == "/app/data/coupons", name


def test_env_coupons_fora_do_git_e_da_imagem():
    assert ".env.coupons" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert ".env.coupons" in (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert "coupon_reader/" in (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
