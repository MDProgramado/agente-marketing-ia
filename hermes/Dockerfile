# Hermes Agent + o servidor MCP do agente de afiliados (stdio), na mesma imagem.
# O Hermes inicia `python -m mcp_server.server` como subprocesso (stdio).
#
# NÃO TESTADO: o build depende de detalhes internos da imagem oficial (usuário
# padrão, python3 com venv). Fixe HERMES_TAG numa versão X.Y.Z publicada.
# Build (contexto = raiz do projeto): docker compose --profile hermes build hermes
ARG HERMES_TAG=stable
FROM nousresearch/hermes-agent:${HERMES_TAG}

USER root
WORKDIR /opt/agente

# Só o necessário para o servidor MCP e o health check (sem o agente inteiro,
# sem tokens). Dependências com versão exata em requirements-mcp.txt.
COPY requirements-mcp.txt ./
RUN python3 -m venv /opt/agente-venv \
    && /opt/agente-venv/bin/pip install --no-cache-dir -r requirements-mcp.txt

COPY config ./config
COPY core/__init__.py core/health.py core/operator.py ./core/
COPY models ./models
COPY services/__init__.py services/coupons.py ./services/
COPY services/marketplaces/__init__.py services/marketplaces/base.py ./services/marketplaces/
COPY mcp_server ./mcp_server
COPY scripts/health_check.py ./scripts/

# Teste do import no build: falha cedo se faltar algo.
RUN DATABASE_URL=sqlite+aiosqlite:////tmp/check.db /opt/agente-venv/bin/python -c "import mcp_server.server"
