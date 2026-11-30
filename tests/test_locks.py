"""Os locks de dependência não podem divergir entre si. Sem rede."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_PIN = re.compile(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==(\S+)", re.M)


def _pins(name: str) -> dict[str, str]:
    return {k.lower(): v for k, v in _PIN.findall((ROOT / name).read_text(encoding="utf-8"))}


def test_lock_do_mcp_usa_as_mesmas_versoes_do_lock_do_agente():
    main, mcp = _pins("requirements.lock"), _pins("requirements-mcp.lock")
    assert mcp, "requirements-mcp.lock vazio"
    divergent = {k: (v, main.get(k)) for k, v in mcp.items() if main.get(k) != v}
    assert divergent == {}, (
        f"requirements-mcp.lock diverge do requirements.lock: {divergent}. Regere com o comando "
        "no topo do requirements-mcp.txt"
    )


def test_lock_do_mcp_tem_hashes():
    text = (ROOT / "requirements-mcp.lock").read_text(encoding="utf-8")
    assert text.count("--hash=sha256:") >= len(_pins("requirements-mcp.lock"))


def test_dependencias_diretas_do_mcp_estao_no_lock():
    names = [re.split(r"[\[=<>]", line.strip())[0].lower()
             for line in (ROOT / "requirements-mcp.txt").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    assert set(names) <= set(_pins("requirements-mcp.lock"))


def test_ferramentas_de_dev_com_versao_exata():
    lines = [line for line in (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    assert lines and all("==" in line for line in lines)
