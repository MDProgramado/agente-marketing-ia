#!/usr/bin/env bash
# Inicialização no Render: agente + dashboard no MESMO serviço (o Render não
# compartilha disco entre serviços, e os dois usam o mesmo banco SQLite).
#
#   AGENT_MODE=dry-run  (padrão) roda UM ciclo simulado: busca na Shopee, calcula
#                       e mostra no log o que postaria, sem enviar nada. O
#                       dashboard continua no ar.
#   AGENT_MODE=run      agente de verdade (posta nos canais). Só faz sentido com
#                       disco persistente (plano pago): sem disco o banco some a
#                       cada reinício e o agente repostaria produtos antigos.
#
# O Render define PORT; o dashboard escuta nela. Se o agente ou o dashboard
# morrer, o container sai e o Render reinicia o serviço.
set -euo pipefail

export DATABASE_URL="${DATABASE_URL:-sqlite+aiosqlite:////app/data/marketing_agent.db}"
export HEARTBEAT_PATH="${HEARTBEAT_PATH:-/app/data/agent_heartbeat}"
PORT="${PORT:-10000}"
MODE="${AGENT_MODE:-dry-run}"

# Migrações antes de tudo: o dashboard precisa das tabelas e assim agente e
# dashboard não migram ao mesmo tempo.
python - <<'PY'
import asyncio
from config.settings import engine
from models.migrations import run_migrations

async def main():
    async with engine.begin() as conn:
        await conn.run_sync(run_migrations)
    await engine.dispose()

asyncio.run(main())
PY

uvicorn dashboard.app:app --host 0.0.0.0 --port "$PORT" --proxy-headers &
DASHBOARD_PID=$!
PIDS=("$DASHBOARD_PID")

# O bash é o PID 1 do container: sem trap ele ignora o SIGTERM do Render, e o
# agente/dashboard só morreriam no SIGKILL (posts podiam ficar em "sending").
stop_all() {
  kill -TERM "${PIDS[@]}" 2>/dev/null || true
  wait || true
}
trap 'stop_all; exit 143' TERM INT

case "$MODE" in
  run)
    echo "render_start: AGENT_MODE=run (posta de verdade)"
    python main.py &
    PIDS+=("$!")
    ;;
  dry-run)
    echo "render_start: AGENT_MODE=dry-run (um ciclo simulado, nada é enviado)"
    python main.py --dry-run || echo "render_start: dry-run terminou com erro (veja o log acima)"
    ;;
  *)
    echo "render_start: AGENT_MODE inválido: '$MODE' (use run ou dry-run)" >&2
    stop_all
    exit 2
    ;;
esac

# Sai quando o primeiro processo que ainda roda terminar (o Render reinicia),
# encerrando o outro antes (nada fica órfão).
set +e
wait -n
STATUS=$?
stop_all
exit "$STATUS"
