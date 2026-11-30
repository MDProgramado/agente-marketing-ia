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

# Usuário sem privilégios; /app/data é o volume do banco.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /app/data/wa \
    && chown -R app:app /app/data
USER app

# Healthcheck fica por serviço no docker-compose.yml (agent e dashboard
# têm checagens diferentes).
CMD ["python", "main.py"]
