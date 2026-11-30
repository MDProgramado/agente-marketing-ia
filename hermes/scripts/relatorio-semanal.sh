#!/usr/bin/env bash
# Cron do Hermes COM LLM (sem --no-agent): o stdout (JSON) vira contexto e o
# modelo só resume. O banco é aberto somente leitura (scripts/report.py).
# Período sem posts nem pedidos termina com {"wakeAgent": false}: o LLM não
# é chamado (custo zero).
# Copie para ~/.hermes/scripts/relatorio-semanal.sh (no container: /opt/data/scripts/).
set -euo pipefail
export DATABASE_URL="sqlite+aiosqlite:////app/data/marketing_agent.db"
cd /opt/agente
exec /opt/agente-venv/bin/python scripts/report.py --days 7 --skip-if-empty
