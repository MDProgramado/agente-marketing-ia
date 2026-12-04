# Leitor do canal de cupons do ML (Telethon). Container próprio: sem o .env do
# agente, sem banco, sem token do bot. Só sobe com
#   docker compose --profile coupons up -d
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Versões exatas e hashes sha256 de tudo (inclusive dependências indiretas).
COPY requirements.lock .
RUN pip install --require-hashes -r requirements.lock

COPY __init__.py __main__.py config.py login.py list_channels.py reader.py store.py ./coupon_reader/

# Mesmo UID 1000 do usuário "app" do agente: os dois gravam no volume coupons.
RUN useradd --create-home --uid 1000 reader \
    && mkdir -p /data/coupons/inbox \
    && chown -R reader:reader /data/coupons
USER reader

ENV COUPONS_DIR=/data/coupons
CMD ["python", "-m", "coupon_reader"]
