# Serviço isolado de envio NÃO OFICIAL ao WhatsApp. Só sobe com
# `docker compose --profile whatsapp up -d` e só envia com WHATSAPP_AUTO=true.
FROM node:22.12.0-bookworm-slim

# git: a dependência libsignal do Baileys vem do GitHub, presa a um commit no lock.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system url."https://github.com/".insteadOf "ssh://git@github.com/"

WORKDIR /app
COPY package.json package-lock.json .npmrc ./
COPY scripts ./scripts
# 1) confere versão/hash fixados no lock; 2) npm ci confere o sha512 de cada pacote.
RUN node scripts/verify-lock.mjs && npm ci --omit=dev && npm cache clean --force

COPY src ./src

RUN mkdir -p /auth /app/data/wa && chown -R node:node /auth /app/data
USER node

ENV NODE_ENV=production
CMD ["node", "src/index.js"]
