#!/usr/bin/env bash
# Cron do Hermes com --no-agent: imprime SÓ quando há problema.
# Saída vazia = nenhuma mensagem; saída com texto = vai para o Telegram.
# Copie para ~/.hermes/scripts/agente-health.sh (no container: /opt/data/scripts/).
#
# Problemas verificados (core/health.py): 0 posts publicados em 24h, erros
# seguidos da Shopee, posts com envio incerto, heartbeat do agente parado.
set -euo pipefail
export DATABASE_URL="sqlite+aiosqlite:////app/data/marketing_agent.db"
export HEARTBEAT_PATH="/app/data/agent_heartbeat"
cd /opt/agente
exec /opt/agente-venv/bin/python scripts/health_check.py
