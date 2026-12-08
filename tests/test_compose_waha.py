"""Isolamento do WAHA no docker-compose.yml.

A sessão do WhatsApp fica só no container do WAHA; o agente só conhece a chave
da API. O WAHA não publica porta para a internet nem recebe variável do agente.
"""
from __future__ import annotations

import re

from tests.test_compose_coupons import COMPOSE, ROOT, SERVICES, _env_files

WAHA = SERVICES["waha"]
PANEL_VARS = {
    "WAHA_DASHBOARD_USERNAME", "WAHA_DASHBOARD_PASSWORD", "WHATSAPP_SWAGGER_USERNAME", "WHATSAPP_SWAGGER_PASSWORD",
}


def _names(filename: str) -> dict[str, str]:
    """Variáveis do arquivo de exemplo, inclusive as comentadas."""
    text = (ROOT / filename).read_text(encoding="utf-8")
    return dict(re.findall(r"^(?:# ?)?([A-Z][A-Z0-9_]*)=(.*)$", text, re.M))


def test_waha_so_no_perfil_proprio_com_versao_fixa_e_motor_gows():
    assert WAHA["profiles"] == ["waha"]
    assert re.fullmatch(r"devlikeapro/waha:gows-\d{4}\.\d+\.\d+", WAHA["image"])
    assert WAHA["environment"]["WHATSAPP_DEFAULT_ENGINE"] == "GOWS"
    assert WAHA["restart"] == "unless-stopped"
    assert WAHA["mem_limit"] == "300m"
    assert "/ping" in " ".join(WAHA["healthcheck"]["test"])


def test_porta_do_waha_so_em_127_0_0_1():
    assert WAHA["ports"] == ["127.0.0.1:3000:3000"]
    assert "network_mode" not in WAHA


def test_waha_so_com_o_env_dele_e_sem_variavel_do_agente():
    assert _env_files(WAHA) == [".env.waha"]
    # Nenhum valor interpolado do .env do agente.
    assert not any("$" in str(v) for v in WAHA["environment"].values())
    assert "WAHA_API_KEY" not in WAHA["environment"]


def test_sessao_so_no_volume_do_waha():
    assert WAHA["volumes"] == ["waha_sessions:/app/.sessions"]
    assert "waha_sessions" in COMPOSE["volumes"]
    for name, service in SERVICES.items():
        if name != "waha":
            assert not any(str(v).startswith("waha_sessions") for v in service.get("volumes") or []), name


def test_agente_e_demais_sem_as_credenciais_do_painel():
    for name, service in SERVICES.items():
        if name != "waha":
            assert ".env.waha" not in _env_files(service), name
            assert not PANEL_VARS & set(service.get("environment") or {}), name
    assert not PANEL_VARS & set(_names(".env.example"))
    assert {"WAHA_URL", "WAHA_API_KEY"} <= set(_names(".env.example"))


def test_chave_da_api_so_no_agente():
    for name, service in SERVICES.items():
        assert "WAHA_API_KEY" not in (service.get("environment") or {}), name


def test_agente_tem_tempo_de_terminar_o_envio_ao_parar():
    from core.agent import WAHA_STOP_SECONDS

    assert int(SERVICES["agent"]["stop_grace_period"].removesuffix("s")) > WAHA_STOP_SECONDS


def test_exemplo_do_waha_sem_valores():
    names = _names(".env.waha.example")
    assert set(names) == PANEL_VARS | {"WAHA_API_KEY"}
    assert not any(v.strip() for v in names.values())


def test_env_waha_fora_do_git_e_da_imagem():
    assert ".env.waha" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert ".env.waha" in (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
