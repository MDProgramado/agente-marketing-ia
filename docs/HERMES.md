# Hermes como operador do agente

Use **depois** que o agente estiver estável em produção. O Hermes Agent
(Nous Research) conversa com você no Telegram e opera o agente por um servidor
MCP que expõe **somente seis ferramentas**:

| Ferramenta | O que faz |
|---|---|
| `get_stats` | posts por status, publicados em 24h por nicho, comissão concluída/pendente, lotes do WhatsApp a postar, canais pausados, problemas |
| `list_pending_posts` | posts do Telegram aguardando aprovação ou na fila |
| `approve_post` | `awaiting_approval` → fila de publicação |
| `reject_post` | descarta um post aguardando ou na fila |
| `add_coupon` | cadastra cupom (código validado, validade futura com fuso) |
| `pause_channel` | pausa o canal de um nicho por N horas (0 = retomar) |

Toda chamada valida a entrada e grava uma linha em `audit_log` (ferramenta,
argumentos, ok/erro). O servidor MCP não recebe segredos: só `DATABASE_URL`,
`TELEGRAM_CHANNELS` e `TIMEZONE`. Ele não vê o token do bot, as chaves da
Shopee e da OpenRouter nem a senha do dashboard.

Para o Hermes aprovar posts, ligue `REQUIRE_APPROVAL=true` no `.env` do agente.
Assim os posts novos ficam em `awaiting_approval` e só saem depois de
`approve_post`.

> Fontes conferidas em 2026-11-28 na documentação oficial
> (hermes-agent.nousresearch.com/docs): Docker (`user-guide/docker`),
> MCP (`user-guide/features/mcp`), aprovações (`user-guide/security`),
> Telegram (`user-guide/messaging/telegram`) e cron (`user-guide/features/cron`).

## 1. Crie um bot do Telegram SÓ para o Hermes

Não reaproveite o bot do agente. O agente já faz `getUpdates` nele (comando
`/feito`), e dois processos lendo o mesmo bot perdem mensagens.
No @BotFather: `/newbot` e guarde o token.

Seu id numérico de usuário: fale com @userinfobot.

## 2. Build e setup (Docker)

O serviço `hermes` do `docker-compose.yml` usa a imagem oficial
`nousresearch/hermes-agent` com o servidor MCP do agente instalado em
`/opt/agente` (ver `hermes/Dockerfile`). Ele monta o volume do banco do agente
em `/app/data` e a pasta de dados do Hermes em `/opt/data`.

```bash
mkdir -p hermes-data            # ou defina HERMES_HOME_DIR=~/.hermes no .env
# Versão fixada em hermes/Dockerfile (ARG HERMES_TAG=v0.23.5); para trocar, edite e rode o build de novo
docker compose --profile hermes build hermes
docker compose --profile hermes run --rm hermes setup   # assistente; grava /opt/data/.env
```

Em `hermes-data/.env` (o `.env` do Hermes, separado do agente):

```
TELEGRAM_BOT_TOKEN=<token do bot do Hermes>
TELEGRAM_ALLOWED_USERS=<seu id numérico>     # allowlist: só você fala com ele
TELEGRAM_HOME_CHANNEL=<seu chat id>          # destino dos avisos do cron
```

Não use `GATEWAY_ALLOW_ALL_USERS=true`.

## 3. Conecte o servidor MCP

Mescle o conteúdo de `hermes/config.example.yaml` em `hermes-data/config.yaml`.
O trecho importante:

```yaml
mcp_servers:
  agente:
    command: "/opt/agente-venv/bin/python"
    args: ["-m", "mcp_server.server"]
    cwd: "/opt/agente"
    env:
      DATABASE_URL: "sqlite+aiosqlite:////app/data/marketing_agent.db"
      TELEGRAM_CHANNELS: '{"pet":"-100...","tecnologia":"-100..."}'   # o mesmo do agente
      TIMEZONE: "America/Sao_Paulo"
    tools:
      include: [get_stats, list_pending_posts, approve_post, reject_post, add_coupon, pause_channel]

approvals:
  mode: smart
```

- `tools.include` é a allowlist: só essas seis ficam visíveis para o modelo
  (no Hermes elas aparecem como `mcp_agente_<ferramenta>`).
- `approvals.mode: smart`: um LLM auxiliar avalia o risco dos comandos; os
  perigosos são negados e os duvidosos pedem sua confirmação. Não use `off`.

Teste a conexão:

```bash
docker compose --profile hermes run --rm hermes mcp test agente
```

## 4. Cron de saúde sem LLM (`--no-agent`)

`hermes/scripts/agente-health.sh` roda `scripts/health_check.py`, que
**imprime só quando há problema**:

- nenhum post publicado no Telegram em 24h;
- `SHOPEE_ERROR_ALERT_THRESHOLD` (padrão 3) erros seguidos na busca da Shopee;
- posts com envio incerto (`unknown`) nas últimas 24h;
- heartbeat do agente parado há mais de 30 min.

Com `--no-agent`, o Hermes entrega o stdout direto, sem chamar o modelo e sem
gastar tokens. Saída vazia não gera mensagem; erro no script vira alerta.

```bash
mkdir -p hermes-data/scripts
cp hermes/scripts/agente-health.sh hermes-data/scripts/
chmod +x hermes-data/scripts/agente-health.sh
docker compose --profile hermes up -d
docker compose --profile hermes exec hermes hermes cron create "every 1h" \
  --no-agent --script agente-health.sh --deliver telegram --name agente-health
docker compose --profile hermes exec hermes hermes cron list
```

O `--script` precisa ser um arquivo em `$HERMES_HOME/scripts/`
(`/opt/data/scripts/`), não um comando. O cron roda dentro do gateway, então o
serviço `hermes` precisa estar de pé.

Sem Hermes, o mesmo script funciona no cron do sistema:
`docker compose exec agent python scripts/health_check.py`.

## 5. Uso

No Telegram, com o bot do Hermes:

- "quantos posts saíram hoje e quanto de comissão pendente?" → `get_stats`
- "mostra os posts aguardando aprovação" → `list_pending_posts`
- "aprova o 42 e rejeita o 43, foto ruim" → `approve_post` / `reject_post`
- "cadastra o cupom PET10 para o nicho pet até domingo 23h59" → `add_coupon`
- "pausa o canal de moda por 6 horas" → `pause_channel`

Auditoria (no servidor):

```bash
docker compose exec agent python -c "import sqlite3; c=sqlite3.connect('/app/data/marketing_agent.db'); print(*c.execute('select at,actor,tool,ok,result from audit_log order by id desc limit 20'), sep='\n')"
```

## O que foi e o que não foi testado

**Testado (2026-11-28):**
- o build de `hermes/Dockerfile` sobre `nousresearch/hermes-agent:v0.23.5`
  (CLI em `/opt/hermes/bin/hermes`, imagem roda como root);
- dentro dessa imagem, o servidor MCP por stdio com o cliente oficial do SDK
  `mcp` 2.3.0: lista exata das 6 ferramentas, `pause_channel` funcionando e o
  erro de validação chegando com a mensagem ("post 1 não existe");
- dentro da imagem, o `agente-health.sh`, com o banco vazio e com o banco
  migrado (imprime os problemas e sai com código 0);
- as seis operações, com validações, auditoria, aprovação e a pausa respeitada
  pelo scheduler (pytest).

**Não testado (exige suas chaves e o Telegram):**
- o Hermes em si: `setup`, gateway do Telegram, `hermes mcp test`,
  `hermes cron create` e a entrega da mensagem do cron;
- se `tools.include` aceita exatamente os nomes acima. Confira com
  `hermes mcp test agente` e pela lista de ferramentas na conversa.
