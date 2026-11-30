"""Checagem de saúde: imprime SÓ quando há problema (saída vazia = tudo bem).

Feito para cron sem LLM (Hermes ``--no-agent``, ou cron do sistema): stdout
vazio não gera mensagem. Problemas verificados em ``core/health.py``: falhas
do agente (0 posts em 24h, erros seguidos da Shopee, envio incerto, heartbeat
parado) e pontos que pedem ação (canal pausado há muito tempo, cupom vencendo,
lote do WhatsApp sem /feito, queda de pedidos por nicho).

Sem repetição: a mesma lista de problemas só é impressa de novo depois de
``--repeat-hours`` (padrão 6). Lista diferente sai na hora. O que já foi
avisado fica em ``app_state`` (chave ``health_last_report``).

Uso (na pasta do projeto, com acesso ao banco):
    python scripts/health_check.py [--repeat-hours 6]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from config.settings import engine  # noqa: E402
from core.health import problems  # noqa: E402
from models.db import AppState  # noqa: E402

STATE_KEY = "health_last_report"
DEFAULT_REPEAT_HOURS = 6.0


async def _should_print(text: str, now: datetime, repeat_hours: float) -> bool:
    """Grava o que foi avisado; True se é novidade ou se já passou o prazo de repetir."""
    async with AsyncSession(engine) as session:
        row = await session.get(AppState, STATE_KEY)
        last = json.loads(row.value) if row else {}
        if not text:
            if row is not None:
                await session.delete(row)  # tudo bem de novo: o próximo problema sai na hora
                await session.commit()
            return False
        last_at = datetime.fromisoformat(last["at"]) if last.get("at") else None
        if last.get("text") == text and last_at and now - last_at < timedelta(hours=repeat_hours):
            return False
        value = json.dumps({"text": text, "at": now.isoformat()}, ensure_ascii=False)
        if row is None:
            session.add(AppState(key=STATE_KEY, value=value))
        else:
            row.value, row.updated_at = value, now
        await session.commit()
    return True


async def main(repeat_hours: float = DEFAULT_REPEAT_HOURS, now: datetime | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # console do Windows não é UTF-8
    now = now or datetime.now(UTC)
    try:
        found = await problems(now)
    except Exception as exc:  # noqa: BLE001 - banco ausente/sem tabelas também é problema
        print(f"⚠️ Agente de afiliados:\n• Não consegui ler o banco do agente ({type(exc).__name__}). "
              "O agente já rodou neste volume?")
        return 0
    text = "⚠️ Agente de afiliados:\n" + "\n".join(f"• {p}" for p in found) if found else ""
    try:
        show = await _should_print(text, now, repeat_hours)
    except Exception:  # noqa: BLE001 - sem gravar o estado, avisa mesmo assim
        show = bool(text)
    if show:
        print(text)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat-hours", type=float, default=DEFAULT_REPEAT_HOURS)
    raise SystemExit(asyncio.run(main(parser.parse_args().repeat_hours)))
