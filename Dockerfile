FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Versões exatas e hashes sha256 de tudo (inclusive dependências indiretas).
# Com hashes no arquivo, o pip recusa qualquer pacote que não bata.
COPY requirements.lock .
RUN pip install --require-hashes -r requirements.lock

COPY . .

# Usuário sem privilégios; /app/data é o volume do banco. /app/data/coupons
# já nasce do UID 1000: o volume coupons (compartilhado com o coupon_reader)
# herda o dono se o agente subir primeiro.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /app/data/wa /app/data/coupons \
    && chown -R app:app /app/data
USER app

# Healthcheck fica por serviço no docker-compose.yml (agent e dashboard
# têm checagens diferentes).
# Padrão seguro: agente em dry-run (AGENT_MODE) + dashboard na porta $PORT,
# como o Render espera. O docker-compose.yml define o próprio comando de cada
# serviço (agent: python main.py; dashboard: uvicorn), então não é afetado.
CMD ["bash", "scripts/render_start.sh"]
