# Hermes Agent + o servidor MCP do agente de afiliados (stdio), na mesma imagem.
# O Hermes inicia `python -m mcp_server.server` como subprocesso (stdio).
#
# Testado com Hermes Agent v0.23.5 (2026-11-28): build, servidor MCP por stdio e
# script de saúde dentro da imagem. Ao trocar de versão, rode o build de novo.
# Build (contexto = raiz do projeto): docker compose --profile hermes build hermes
ARG HERMES_TAG=v0.23.5
FROM nousresearch/hermes-agent:${HERMES_TAG}

USER root
WORKDIR /opt/agente

# Só o necessário para o servidor MCP e o health check (sem o agente inteiro,
# sem tokens). Versões e hashes em requirements-mcp.lock (as mesmas do
# requirements.lock do agente): o pip recusa qualquer pacote que não bata.
COPY requirements-mcp.lock ./
RUN python3 -m venv /opt/agente-venv \
    && /opt/agente-venv/bin/pip install --no-cache-dir --require-hashes -r requirements-mcp.lock

COPY config ./config
COPY core/__init__.py core/health.py core/operator.py core/wa_state.py core/window.py ./core/
COPY models ./models
COPY services/__init__.py services/coupons.py ./services/
COPY services/marketplaces/__init__.py services/marketplaces/base.py ./services/marketplaces/
COPY mcp_server ./mcp_server
COPY scripts/health_check.py scripts/report.py ./scripts/

# Usuário de execução: a imagem oficial inicia como root (exigência do init
# s6) e cada serviço roda como "hermes" via s6-setuidgid; o UID vem de
# HERMES_UID no docker-compose.yml. /opt/agente fica de root e só leitura.

# Teste do import no build: falha cedo se faltar algo.
RUN DATABASE_URL=sqlite+aiosqlite:////tmp/check.db /opt/agente-venv/bin/python -c "import mcp_server.server, scripts.health_check, scripts.report"
