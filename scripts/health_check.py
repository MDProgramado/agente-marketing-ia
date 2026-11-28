"""Checagem de saúde: imprime SÓ quando há problema (saída vazia = tudo bem).

Feito para cron sem LLM (Hermes ``--no-agent``, ou cron do sistema): stdout
vazio não gera mensagem. Problemas verificados: 0 posts publicados em 24h,
erros seguidos da Shopee, posts com envio incerto e heartbeat parado.

Uso (na pasta do projeto, com acesso ao banco):
    python scripts/health_check.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.health import problems  # noqa: E402


async def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # console do Windows não é UTF-8
    try:
        found = await problems()
    except Exception as exc:  # noqa: BLE001 - banco ausente/sem tabelas também é problema
        found = [f"Não consegui ler o banco do agente ({type(exc).__name__}). O agente já rodou neste volume?"]
    if found:
        print("⚠️ Agente de afiliados:\n" + "\n".join(f"• {p}" for p in found))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
