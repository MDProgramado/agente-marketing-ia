"""Exemplo de config do Hermes: o MCP recebe a meta e a janela do agente.

O MCP só vê o ``env:`` do ``config.yaml`` do Hermes, não o ``.env`` do agente.
Sem a meta e a janela, o ``get_stats`` mostraria os padrões.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from tests.test_dashboard_env import TARGET_AND_WINDOW

ROOT = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((ROOT / "hermes" / "config.example.yaml").read_text(encoding="utf-8"))


def _env_example() -> dict[str, str]:
    values = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        name, sep, value = line.partition("=")
        if sep and not line.startswith("#"):
            values[name.strip()] = value.strip()
    return values


def test_mcp_do_hermes_recebe_a_meta_e_a_janela_do_agente():
    env = CONFIG["mcp_servers"]["agente"]["env"]
    example = _env_example()
    assert {name: env.get(name) for name in TARGET_AND_WINDOW} == {name: example[name] for name in TARGET_AND_WINDOW}
