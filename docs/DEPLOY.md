# Deploy numa VPS Linux (Locaweb)

Passo a passo para rodar o agente e o dashboard numa VPS com Ubuntu 22.04/24.04
usando Docker Compose. O dashboard **não** é exposto direto na internet: ele
escuta só em `127.0.0.1:8000` e o acesso externo passa por um proxy reverso
(Caddy) com HTTPS automático.

```
Internet ──443/HTTPS──▶ Caddy (host) ──▶ 127.0.0.1:8000 dashboard ─┐
                                                                  ├─ volume "data" (SQLite)
                          agent (sem portas) ─────────────────────┘
```

## 0. Pré-requisitos

- VPS Locaweb com Ubuntu, acesso SSH como root ou usuário com `sudo`.
- Um domínio ou subdomínio (ex.: `painel.seudominio.com.br`) com registro **A**
  apontando para o IP da VPS. Necessário para o certificado HTTPS.
- Credenciais: Shopee Affiliate Open API (App ID/Secret), token do bot do
  Telegram (bot admin de cada canal), chave da OpenRouter.

## 1. Preparar o servidor

```bash
ssh root@IP_DA_VPS

apt update && apt upgrade -y
adduser deploy                # usuário sem root para rodar a aplicação
usermod -aG sudo deploy

# Firewall: só SSH, HTTP e HTTPS. A porta 8000 NÃO é liberada.
apt install -y ufw
ufw allow OpenSSH
ufw allow 80/tcp
ufw allow 443/tcp
ufw enable
```

> Se o painel da Locaweb tiver firewall próprio, libere lá também só 22, 80 e 443.

## 2. Instalar o Docker (repositório oficial)

```bash
apt install -y ca-certificates curl
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
  https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  > /etc/apt/sources.list.d/docker.list
apt update
apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

usermod -aG docker deploy     # permite rodar docker sem sudo (relogue depois)
docker --version && docker compose version
```

> O Docker publica portas passando por cima do `ufw`. Por isso o compose
> publica o dashboard só em `127.0.0.1:8000`; não troque para `8000:8000`.

## 3. Clonar o projeto

```bash
su - deploy
git clone https://github.com/SEU_USUARIO/SEU_REPO.git agente
cd agente
```

## 4. Configurar o `.env`

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Preencha no mínimo:

| Variável | Observação |
|---|---|
| `OPENROUTER_API_KEY` | chave da OpenRouter |
| `TELEGRAM_BOT_TOKEN` | token do BotFather |
| `TELEGRAM_CHANNELS` | JSON numa linha, por grupo: `{"grupo_pet":"-100…","grupo_casa":"-100…"}` ([GRUPOS.md](GRUPOS.md)) |
| `SHOPEE_API_APP_ID` / `SHOPEE_API_SECRET` | painel de afiliados → Open API |
| `DASHBOARD_PASSWORD` | senha forte (ex.: `openssl rand -base64 24`) |

Não precisa mexer em `DATABASE_URL` nem `HEARTBEAT_PATH`: o compose define os
dois apontando para o volume `/app/data`.

Para descobrir o `chat_id` de cada canal: adicione o bot como admin, publique
algo no canal e rode (fora do container, com Python 3.12+ e as dependências, ou
dentro do container depois do passo 5):

```bash
docker compose run --rm agent python scripts/debug_telegram.py
docker compose run --rm agent python scripts/debug_telegram.py --test
```

## 5. Testar antes de ligar

```bash
docker compose build
# Confere a Shopee com credenciais reais (gera 1 link curto):
docker compose run --rm agent python scripts/smoke_shopee.py
# Ciclo simulado: mostra o que postaria, sem enviar nada:
docker compose run --rm agent python main.py --dry-run
```

## 6. Subir

```bash
docker compose up -d
docker compose ps          # os dois devem ficar "healthy" (o agent leva ~1 min)
```

## 6.1 Aprovar posts pelo bot admin (sem Hermes)

Com `REQUIRE_APPROVAL=true` no `.env`, os posts novos ficam em
`awaiting_approval` até alguém aprovar. Sem o Hermes, aprove pelo próprio bot
do agente, conversando com ele no chat do `ADMIN_CHAT_ID` (outros chats são
ignorados):

| Comando | O que faz |
|---|---|
| `/pendentes` | lista até 10 posts aguardando aprovação ou na fila: id, nicho, título, preço, cupom, link e prévia da legenda (250 caracteres) |
| `/ver <id>` | mostra a legenda completa (sem tags), status, nicho, preço, cupom e link |
| `/aprovar <id>` | aprova o post (vai para a fila) e libera o item do WhatsApp ligado a ele |
| `/rejeitar <id> [motivo]` | rejeita o post e o item do WhatsApp ainda não postado (motivo até 200 caracteres) |
| `/aprovar_todos` | aprova só os posts aguardando aprovação vistos no último `/pendentes` (válido por 30 min; a lista é consumida) |
| `/wa_status`, `/wa_off [motivo]`, `/wa_on` | envio aos grupos do WhatsApp, com `WHATSAPP_MODE=waha` (ver [WHATSAPP.md](WHATSAPP.md)) |
| `/ajuda` | lista todos os comandos |

Os comandos usam as mesmas funções das ferramentas MCP do Hermes (mesma
validação) e ficam no `audit_log` com actor `admin`. `/aprovar_todos` só
aprova ids do último `/pendentes`; rode `/pendentes` antes, confira a lista e,
se ela expirou ou já foi consumida, rode `/pendentes` de novo.

## 7. Logs

```bash
docker compose logs -f agent          # agente + scheduler + métricas
docker compose logs -f dashboard
docker compose logs --since 1h agent
```

Os logs são rotacionados (10 MB × 5 arquivos por serviço).

## 8. Proxy reverso com HTTPS (Caddy)

O Caddy emite e renova o certificado Let's Encrypt sozinho.

```bash
sudo apt install -y debian-keyring debian-archive-keyring apt-transport-https curl
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
  | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
  | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt update && sudo apt install -y caddy
```

`/etc/caddy/Caddyfile`:

```caddy
painel.seudominio.com.br {
    encode gzip
    header {
        Strict-Transport-Security "max-age=31536000"
        X-Content-Type-Options nosniff
        X-Frame-Options DENY
        Referrer-Policy no-referrer
    }
    reverse_proxy 127.0.0.1:8000
}
```

```bash
sudo systemctl reload caddy
curl -I https://painel.seudominio.com.br/health    # 200
curl -I https://painel.seudominio.com.br/          # 401 sem senha (esperado)
```

O dashboard usa HTTP Basic: **só acesse por HTTPS**, senão a senha trafega em
texto claro.

## 9. Atualizar a aplicação

```bash
cd ~/agente
git pull
docker compose up -d --build
```

As migrações do banco rodam automaticamente quando o agente sobe.

## 10. Backup do banco

O SQLite está em WAL; use o comando de backup do próprio SQLite (copiar o
arquivo com o app rodando pode gerar cópia inconsistente):

```bash
mkdir -p ~/backups
docker compose exec agent python -c "import sqlite3; s=sqlite3.connect('/app/data/marketing_agent.db'); d=sqlite3.connect('/app/data/backup.db'); s.backup(d); d.close()"
docker compose cp agent:/app/data/backup.db ~/backups/marketing_agent-$(date +%F).db
```

Agende com `crontab -e` (ex.: diariamente às 3h) e copie os backups para fora da VPS.

## 11. Dependências

- `requirements.txt`: dependências **diretas**, com intervalos compatíveis.
- `requirements.lock`: versões **exatas** e hashes sha256 de todas as
  dependências (diretas e indiretas), com marcadores de plataforma, então o
  mesmo arquivo vale no Linux (Docker) e no Windows. O Dockerfile instala só
  dele (`pip install --require-hashes -r requirements.lock`).
- `requirements-mcp.txt` / `requirements-mcp.lock`: o mínimo do servidor MCP
  para a imagem do Hermes. O `.txt` só lista os nomes; o `.lock` (com hashes)
  sai do `requirements.lock`, então as versões são as mesmas que os testes
  usam. O `tests/test_locks.py` falha se os dois locks divergirem.
- `requirements-dev.txt`: pytest, pytest-cov e ruff com versão exata.

Para atualizar (ex.: depois de mudar o `requirements.txt`):

```bash
pip install uv
# --exclude-newer: não aceita versões publicadas nas últimas 2 semanas
uv pip compile requirements.txt --universal --python-version 3.12 --generate-hashes   --exclude-newer "$(date -u -d '14 days ago' +%Y-%m-%d)" --no-header -o requirements.lock
# o lock do MCP segue o do agente (sempre depois do anterior):
uv pip compile requirements-mcp.txt -c requirements.lock --universal --python-version 3.12 --generate-hashes --no-header -o requirements-mcp.lock
```

Depois, teste numa venv limpa antes de commitar:

```bash
python -m venv /tmp/venv-lock && /tmp/venv-lock/bin/pip install -r requirements.lock
/tmp/venv-lock/bin/pip install -r requirements-dev.txt && /tmp/venv-lock/bin/python -m pytest
```

## 12. Rotação de chaves

Troque uma chave sempre que ela possa ter vazado (print, log, commit, máquina
de terceiros) e, por rotina, a cada poucos meses.

> **Pendência conhecida:** commits antigos deste repositório (público) contêm
> um `.env` com `TELEGRAM_BOT_TOKEN`, `OPENROUTER_API_KEY` e `SERPER_API_KEY`.
> Apagar o arquivo não remove do histórico: **essas chaves precisam ser
> revogadas**. O CI (gitleaks) varre só os commits novos, então não acusa
> esses antigos.

Regra geral: gere a chave nova, troque no `.env` do servidor, recrie os
containers (`docker compose up -d`; o `.env` só é lido na criação), teste e
só então revogue a antiga. Nunca cole chaves em issue, chat ou commit.

### Telegram (bot do agente)

1. No @BotFather: `/revoke`, escolha o bot e copie o token novo. O antigo para
   de funcionar na hora, então faça a troca em seguida.
2. No `.env`: `TELEGRAM_BOT_TOKEN=<token novo>`.
3. `docker compose up -d agent` e teste: `docker compose exec agent python
   scripts/debug_telegram.py --test`. Deve chegar a mensagem de teste em cada
   canal.

Os canais, os `chat_id` e o `ADMIN_CHAT_ID` não mudam. O bot do Hermes, se
existir, é outro bot: troque o token dele no `.env` do Hermes, do mesmo jeito.

### OpenRouter (LLM da legenda)

1. Em openrouter.ai → **Keys** → **Create Key**. Confira se há créditos.
2. No `.env`: `OPENROUTER_API_KEY=<chave nova>` e `docker compose up -d agent`.
3. Teste com `docker compose exec agent python main.py --dry-run`: as legendas
   devem vir com frases diferentes, e não com o texto padrão "Achado da Shopee".
4. Volte em **Keys** e apague a chave antiga.

### Serper (não é mais usado)

1. No painel da serper.dev, apague a chave antiga.
2. Remova a linha `SERPER_API_KEY` do `.env` (o código não usa mais).

### Shopee Affiliate (Open API)

1. No painel de afiliados da Shopee, na área da Open API, gere um novo
   **Secret** para o seu App ID.
2. No `.env`: `SHOPEE_API_SECRET=<novo>` (e `SHOPEE_API_APP_ID`, se mudou), e
   `docker compose up -d agent`.
3. Teste: `docker compose exec agent python scripts/smoke_shopee.py`. Tem que
   gerar um link curto. "Invalid Signature" significa secret errado.

### Senha do dashboard

1. Gere uma nova: `openssl rand -base64 24`.
2. No `.env`: `DASHBOARD_PASSWORD=<nova>` e `docker compose up -d dashboard`.
3. Abra o dashboard pelo HTTPS: a senha antiga deve dar 401.

### Depois de rotacionar

- `docker compose ps`: todos os serviços `healthy`.
- `docker compose logs --since 10m agent | grep -i -E "erro|invalid|unauthorized"`
  deve voltar vazio.
- Se quiser que uma varredura do histórico inteiro com gitleaks não acuse mais
  as chaves antigas (já revogadas), rode `gitleaks git --report-path r.json`
  e adicione as *fingerprints* dos achados num `.gitleaksignore`.

## Problemas comuns

| Sintoma | Causa provável |
|---|---|
| agent reinicia com `TELEGRAM_CHANNELS é obrigatório` | variável vazia ou `TELEGRAM_CHAT_ID` antigo no `.env` |
| agent reinicia com `SHOPEE_API_APP_ID e SHOPEE_API_SECRET são obrigatórios` | credenciais da Shopee ausentes |
| dashboard não sobe: `DASHBOARD_PASSWORD é obrigatório` | senha não definida |
| dashboard fica esperando | ele só sobe quando o agent está `healthy` |
| posts com status `unknown` | o processo caiu durante um envio; confira o canal antes de reenviar manualmente |
| nenhum post sai | fora de `POSTING_HOURS_*`, limite diário atingido, ou bot sem permissão no canal (veja `docker compose logs agent`) |
