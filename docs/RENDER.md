# Deploy no Render (teste no plano gratuito)

> **Não testado ainda.** `render.yaml` e `scripts/render_start.sh` foram
> escritos sem rodar no Render nem no Docker local. Se algo falhar, mande o log
> do deploy.

O agente e o dashboard rodam **no mesmo serviço**, porque o Render não
compartilha disco entre serviços e os dois usam o mesmo banco SQLite. O
`scripts/render_start.sh` aplica as migrações, sobe o dashboard na porta
`PORT` do Render e roda o agente.

## Limites do plano gratuito (por isso o padrão é teste)

- **Dorme:** o serviço para depois de 15 minutos sem visitas. Dormindo, o
  agente não roda.
- **Sem disco persistente:** o banco é apagado a cada deploy ou reinício,
  junto com o histórico de preço, os produtos já enviados e o cooldown. Em
  modo real, o agente repostaria produtos antigos.

Por isso o padrão é `AGENT_MODE=dry-run`: o agente roda **um ciclo
simulado**, mostra no log o que postaria e **não envia nada**. O dashboard
fica no ar.

Para produção: plano pago (Starter), o bloco `disk` do `render.yaml`
descomentado (montado em `/app/data`) e `AGENT_MODE=run`.

## Opção A: corrigir o serviço que você já criou

Em **Settings → Build & Deploy**:

| Campo | Valor |
|---|---|
| Runtime | Docker |
| Root Directory | *(vazio)* |
| Dockerfile Path | `./Dockerfile` |
| Docker Build Context Directory | `.` |
| Docker Command | `bash scripts/render_start.sh` |
| Health Check Path | `/health` |
| Build Command / Start Command | *(vazios: com Docker não se usa)* |

O erro `lstat /opt/render/project/src/npm install -r requirements.tx` veio de
um comando digitado no campo de **diretório**. O Render tentou usar o texto
como caminho de pasta.

Em **Environment**, crie as variáveis. Os valores são os do seu `.env`
local; **nunca** os coloque no repositório:

| Variável | Valor |
|---|---|
| `AGENT_MODE` | `dry-run` |
| `DATABASE_URL` | `sqlite+aiosqlite:////app/data/marketing_agent.db` |
| `HEARTBEAT_PATH` | `/app/data/agent_heartbeat` |
| `TIMEZONE` | `America/Sao_Paulo` |
| `DASHBOARD_USER` | `admin` |
| `DASHBOARD_PASSWORD` | senha forte (ex.: `openssl rand -base64 24`) |
| `OPENROUTER_API_KEY` | a sua |
| `TELEGRAM_BOT_TOKEN` | o seu |
| `TELEGRAM_CHANNELS` | o JSON do seu `.env`, numa linha |
| `SHOPEE_API_APP_ID` / `SHOPEE_API_SECRET` | os seus |

Depois: **Manual Deploy → Deploy latest commit**.

## Opção B: Blueprint

**New → Blueprint**, escolha este repositório. O Render lê o `render.yaml`,
cria o serviço já configurado e pede os valores das variáveis marcadas como
segredo (`sync: false`). Se usar esta opção, apague o serviço antigo para não
ficarem dois.

## Como saber se funcionou

1. No log do deploy aparecem `Migração ...`, depois
   `render_start: AGENT_MODE=dry-run` e o ciclo simulado: `🎲 Categoria: ...`,
   `🔎 N produtos encontrados` e as linhas `[DRY-RUN] Postaria em ...`.
2. `https://<seu-servico>.onrender.com/health` responde `{"status":"ok",...}`.
3. `https://<seu-servico>.onrender.com/` pede usuário e senha (o
   `DASHBOARD_USER`/`DASHBOARD_PASSWORD`) e abre o dashboard.

Erros comuns:
- `TELEGRAM_CHANNELS é obrigatório`: a variável está vazia ou com JSON
  inválido.
- `SHOPEE_API_APP_ID e SHOPEE_API_SECRET são obrigatórios`: faltam as chaves
  da Shopee.
- `DASHBOARD_PASSWORD é obrigatório`: falta a senha do dashboard.
- O deploy não fica "Live": veja se o log mostra o uvicorn escutando em
  `0.0.0.0:<PORT>`.

## Segurança

- O dashboard usa HTTP Basic. O Render já serve com HTTPS, então acesse
  sempre pelo endereço `https://`.
- As variáveis do Render ficam no painel, não no Git. Se você rotacionar uma
  chave (docs/DEPLOY.md, "Rotação de chaves"), troque também aqui.
