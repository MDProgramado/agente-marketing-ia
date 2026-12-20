# Hermes como operador do agente

Use **depois** que o agente estiver estável em produção. O Hermes Agent
(Nous Research) conversa com você no Telegram e opera o agente por um servidor
MCP. **O que é garantido:** o servidor MCP do agente expõe exatamente oito
ferramentas (testado). **O que não é garantido só pelo MCP:** o Hermes tem
ferramentas próprias (terminal, arquivos, navegador) que o `tools.include` não
filtra; elas precisam ser desligadas na config do Hermes (seção
"Isolamento", abaixo).

As oito ferramentas do servidor MCP:

| Ferramenta | O que faz |
|---|---|
| `get_stats` | posts por status, publicados em 24h por nicho, comissão concluída/pendente, WhatsApp (lotes a postar, mensagens enviadas aos grupos em 24h e kill switch), canais pausados, problemas e o estoque por grupo (`stock_by_group`: candidatas, publicadas hoje / meta e última busca) |
| `list_pending_posts` | posts do Telegram aguardando aprovação ou na fila |
| `approve_post` | `awaiting_approval` → fila de publicação |
| `reject_post` | descarta um post aguardando ou na fila |
| `add_coupon` | cadastra cupom **pendente de revisão** (código validado, validade futura com fuso, `source` shopee/mercadolivre/amazon); só vale nos posts depois de `/cupom_ok <id>` no bot do agente |
| `pause_channel` | pausa o canal de um grupo (ex.: `grupo_pet`) por N horas (0 = retomar) |
| `search_offers` | busca ofertas **sem publicar**, por categoria ou termo livre, e devolve ids (`b1`, `b2`…) válidos por 2 horas (seção 5b) |
| `publish_offers` | publica pelo fluxo normal as ofertas escolhidas de uma busca (seção 5b) |

Toda chamada valida a entrada e grava uma linha em `audit_log` (ferramenta,
argumentos, ok/erro). O servidor MCP não recebe segredos. As variáveis dele
(no `env:` do `config.yaml` do Hermes):

| Variável | Para quê |
|---|---|
| `DATABASE_URL` | banco do agente (volume montado em `/app/data`) |
| `TELEGRAM_CHANNELS` | o mesmo JSON do agente: grupo → chat_id (não é segredo) |
| `TIMEZONE` | fuso das datas (padrão `America/Sao_Paulo`) |
| `TELEGRAM_TARGET_PER_GROUP_PER_DAY`, `MAX_POSTS_PER_CHANNEL_PER_DAY` | meta do estoque por grupo no `get_stats` (a menor das duas); os mesmos valores do `.env` do agente |
| `PUBLISH_START_HOUR`, `PUBLISH_END_HOUR` | janela de postagem: o `get_stats` conta as publicadas desde o início dela, como o agente; os mesmos valores do `.env` do agente |
| `OPERATOR_ACTOR` | nome gravado no `audit_log` (padrão `hermes`) |
| `HEARTBEAT_PATH` | arquivo de heartbeat do agente, usado no `get_stats`/saúde |
| `WHATSAPP_MODE` | `waha` liga os alertas do envio aos grupos do WhatsApp; o mesmo valor do `.env` do agente (ver `docs/WHATSAPP.md`) |
| `COUPONS_ENABLED`, `COUPONS_DIR` | alertas do `coupon_reader` na saúde. O `docker-compose.yml` já passa os dois ao serviço `hermes` (`COUPONS_ENABLED` vem do `.env`; volume montado só para leitura). Fora do compose, defina `true` e `/app/data/coupons` (ver `docs/CUPONS.md`) |

Ele não vê o token do bot, as chaves da Shopee e da OpenRouter nem a senha do
dashboard.

Para o Hermes aprovar posts, ligue `REQUIRE_APPROVAL=true` no `.env` do agente.
Assim os posts novos ficam em `awaiting_approval` e só saem depois de
`approve_post`. Sem o Hermes, o admin aprova pelo bot do agente (`/pendentes`, `/ver`, `/aprovar`, `/rejeitar`, `/aprovar_todos`; ver `docs/DEPLOY.md`, seção 6.1);
essas ações entram no `audit_log` com actor `admin`.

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
      TELEGRAM_CHANNELS: '{"grupo_pet":"-100...","grupo_casa":"-100..."}'   # o mesmo do agente
      TIMEZONE: "America/Sao_Paulo"
      # Meta e janela do estoque no get_stats: os mesmos valores do .env do agente.
      TELEGRAM_TARGET_PER_GROUP_PER_DAY: "30"
      MAX_POSTS_PER_CHANNEL_PER_DAY: "8"
      PUBLISH_START_HOUR: "8"
      PUBLISH_END_HOUR: "23"
    tools:
      include: [get_stats, list_pending_posts, approve_post, reject_post, add_coupon, pause_channel,
                search_offers, publish_offers]
    timeout: 120   # search_offers e publish_offers esperam o agente por até 100 s

approvals:
  mode: smart
```

- `tools.include` é a allowlist: só essas oito ficam visíveis para o modelo
  (no Hermes elas aparecem como `mcp_agente_<ferramenta>`).
- `approvals.mode: smart`: um LLM auxiliar avalia o risco dos **comandos de
  shell**; os perigosos são negados e os duvidosos pedem sua confirmação. Não
  use `off`. **Atenção:** ele não avalia chamadas MCP. Com o servidor em
  `trust: full` (padrão), as oito ferramentas rodam sem pedir confirmação; a
  proteção delas é a validação e a auditoria do próprio servidor.

Teste a conexão:

```bash
docker compose --profile hermes run --rm hermes mcp test agente
```

## 3b. Isolamento (ferramentas nativas e usuário)

Por que importa: o container do Hermes monta o volume do banco do agente em
leitura e escrita. Com a ferramenta nativa `terminal` ligada, o modelo poderia
rodar `sqlite3` direto no banco e pular toda a validação e a auditoria do MCP.

**Ferramentas nativas.** O `hermes/config.example.yaml` usa duas chaves
documentadas:

- `platform_toolsets: { telegram: [mcp-agente] }`: no Telegram, habilita só o
  toolset do servidor MCP `agente`, deixando de fora `terminal`, `file`,
  `code_execution` e `browser` (o padrão `hermes-telegram` inclui todos);
- `approvals.deny: ["*"]`: segunda barreira. Se algum comando de shell ainda
  for tentado, ele é negado antes de qualquer modo ou `--yolo`.
- `agent.disabled_toolsets`: remove terminal, arquivos, execução de código,
  navegador, web e delegação em **todas** as plataformas, mesmo que alguma
  lista os inclua;
- `approvals.cron_mode` / `single_query_mode` / `unattended_mode: deny`:
  onde não há humano para responder, o pedido é negado (não aprovado sozinho);
- `agent.max_turns: 15` (o padrão é ilimitado) e `cron.allow_agent_scheduling:
  false` (um job não cria outros);
- servidor MCP com `resources: false`, `prompts: false` e `sampling.enabled:
  false`.

**Usuário.** A imagem oficial inicia como root só para o init (s6-overlay) e
roda cada serviço como o usuário `hermes` (`s6-setuidgid`). Rodar com
`--user` não é suportado pela imagem; o jeito documentado é `HERMES_UID` /
`HERMES_GID`. O compose define `HERMES_UID=1000`, o mesmo do usuário `app`
do agente, dono do volume do banco. O código do servidor MCP em `/opt/agente`
fica de root e só leitura. A imagem também define
`HERMES_WRITE_SAFE_ROOT=/opt/data`, então `write_file`/`patch` só escrevem em
`/opt/data`.

**Conferido no código-fonte da tag v0.23.5 (2026-11-30):**
`platform_toolsets.telegram: [mcp-agente]` é aceito ("a list that names servers
gets only those"; `mcp-<servidor>` é alias do toolset do servidor). Ressalva do
código: toolsets de **plugins instalados** entram mesmo numa lista explícita.
Por isso, não instale plugins nesse Hermes e confira com `/tools list`.

**O que NÃO foi possível confirmar** (confira antes de usar):

1. O comportamento na prática, numa instalação rodando: só o `/tools list`
   mostra o conjunto final. A documentação também se contradiz sobre a chave de
   topo `toolsets` (obsoleta e ignorada segundo o `cli-config.yaml.example`).
2. A interação de `approvals.deny: ["*"]` com o modo `smart`. Segundo a
   documentação, o deny é uma política de comandos de shell, não um sandbox
   do sistema operacional.
3. Não há chave documentada para deixar o próprio container do gateway com
   sistema de arquivos só leitura. O isolamento descrito na documentação vale
   para os containers de sandbox do terminal, não para o gateway.

Como conferir depois de subir: no Telegram, mande `/tools list` ao bot do
Hermes. Devem aparecer só as ferramentas `mcp_agente_*`. Se aparecer
`terminal`, `read_file` ou `write_file`, não use em produção: desligue no
`hermes tools` (interface por plataforma) e confira de novo.

## 4. Cron de saúde sem LLM (`--no-agent`)

`hermes/scripts/agente-health.sh` roda `scripts/health_check.py`, que
**imprime só quando há problema**.

Falhas do agente:
- nenhum post publicado no Telegram em 24h;
- `SHOPEE_ERROR_ALERT_THRESHOLD` (padrão 3) erros seguidos na busca da Shopee;
- posts com envio incerto (`unknown`) nas últimas 24h;
- heartbeat do agente parado há mais de 30 min;
- com `COUPONS_ENABLED`, heartbeat do `coupon_reader` parado há mais de 15 min
  e mensagens do canal de cupons em `failed/` (ver `docs/CUPONS.md`);
- com `WHATSAPP_MODE=waha`, kill switch ligado, sessão do WhatsApp fora de
  `WORKING` ou mais de 24h sem envio com posts na fila (ver `docs/WHATSAPP.md`).

O que pede ação sua:
- canal pausado há mais de `HEALTH_PAUSE_ALERT_HOURS` (24h);
- cupom ativo vencendo nas próximas 24h;
- lote do WhatsApp sem `/feito` há mais de `HEALTH_BATCH_ALERT_HOURS` (12h);
- nicho com pedidos dos últimos 7 dias abaixo da metade da média semanal das
  4 semanas anteriores (só em nicho com média de pelo menos
  `HEALTH_MIN_WEEKLY_ORDERS`, 5 por semana).

A mesma lista de avisos não se repete por 6 horas (`--repeat-hours`); uma
lista nova sai na hora.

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

## 4b. Relatórios por nicho (cron com LLM, sem ferramentas)

`scripts/report.py` monta um JSON por nicho: publicados, pedidos, comissão
concluída e pendente, comissão por post, 3 produtos que mais venderam e os
horários que venderam, com o período anterior para comparar. Ele abre o banco
**somente leitura**. O cron do Hermes recebe esse JSON como contexto e o
modelo só escreve o resumo: com `platform_toolsets.cron: []` ele não tem
nenhuma ferramenta, então não consegue agir, mesmo que um título de produto
traga instruções maliciosas.

Período sem posts e sem pedidos termina com `{"wakeAgent": false}`: o Hermes
não chama o modelo (custo zero).

```bash
cp hermes/scripts/relatorio-diario.sh hermes/scripts/relatorio-semanal.sh hermes-data/scripts/
chmod +x hermes-data/scripts/relatorio-*.sh

# Diário, 8h: resumo curto e UMA ação de captação.
docker compose --profile hermes exec hermes hermes cron create "0 8 * * *"   "Resuma o JSON em até 6 linhas, por nicho. Compare com o período anterior. Termine com UMA ação concreta para atrair mais clientes hoje (qual nicho divulgar, em que horário, com qual produto). Não invente números: use só o JSON. Se nada relevante mudou, responda só [SILENT]."   --script relatorio-diario.sh --name relatorio-diario   --timezone America/Sao_Paulo --reasoning-effort low --deliver telegram

# Semanal, segunda 9h, comparando com o relatório anterior (--continuity).
docker compose --profile hermes exec hermes hermes cron create "0 9 * * 1"   "Analise a semana: melhores e piores nichos por comissão por post, horários que vendem e produtos campeões. Compare com o relatório anterior. Liste 3 ações para crescer a audiência e as vendas na próxima semana. Use só o JSON."   --script relatorio-semanal.sh --name relatorio-semanal --continuity   --timezone America/Sao_Paulo --deliver telegram
```

- `[SILENT]` na resposta suprime a mensagem; falha do job sempre é entregue.
- Para separar relatórios e alertas em tópicos, use
  `--deliver telegram:<chat_id>:<thread_id>`.
- `cron.model` no `config.yaml` define um modelo barato só para esses jobs.
- Confira com `hermes cron list`, `hermes cron runs` e `hermes cron doctor`.

**Não faça:** pôr `approve_post` ou outras ferramentas de escrita no cron (um
LLM aprovando não acrescenta garantia; para autonomia total use
`REQUIRE_APPROVAL=false`, os filtros do código já decidem o que sai), nem
entregar o cron num canal público (o LLM só escreve a frase de copy dos posts).

## 5. Uso

No Telegram, com o bot do Hermes:

- "quantos posts saíram hoje e quanto de comissão pendente?" → `get_stats`
- "como está o estoque dos grupos?" → `get_stats` (`stock_by_group`)
- "mostra os posts aguardando aprovação" → `list_pending_posts`
- "aprova o 42 e rejeita o 43, foto ruim" → `approve_post` / `reject_post`
- "cadastra o cupom PET10 para o grupo_pet até domingo 23h59" → `add_coupon`
- "pausa o canal de moda por 6 horas" → `pause_channel`
- "traz ofertas de cabelo" → `search_offers`
- "publica b1 e b3" → `publish_offers`

## 5b. Busca sob demanda

O admin pede uma busca, escolhe o que vale e manda publicar:

1. **"traz ofertas de cabelo"** → `search_offers(query="cabelo")`.
   - `query` é uma categoria de `config/routing.py` (`beleza`, `automotivo`,
     `pet`…) ou um termo livre (`secador de cabelo`, `air fryer`).
   - Com categoria: na Shopee, uma keyword da categoria; no Mercado Livre, o
     id da categoria (só Full). Com termo livre: a busca por palavra nos dois.
   - `source`: `shopee`, `mercadolivre` ou `ambos` (padrão). O Mercado Livre
     exige o `ml_service`; sem ele, a resposta traz uma nota e só a Shopee.
   - `limit`: de 1 a 10 (padrão 5).
2. A resposta lista, por oferta: id (`b1`, `b2`…), título, preço, desconto,
   nota, score, fonte e grupos de destino. **Nada é publicado.**
   - Os filtros são os do ciclo: desconto mínimo e AMS da Shopee e score
     mínimo. A categoria é conferida pelo título, e só entram grupos com canal.
     No termo livre, se o título não diz a categoria ("Fritadeira Oven 12L" na
     busca `air fryer`), vale a do próprio termo, quando ele aponta uma.
   - Oferta sem imagem ou sem link do produto não entra (o fluxo normal a
     recusaria).
   - Grupo com o item já na fila ou em cooldown fica de fora; oferta sem
     nenhum grupo livre é descartada. `discarded` conta os descartes por motivo.
   - Os ids valem por **2 horas**.
3. **"publica b1 e b3"** → `publish_offers(ids=["b1", "b3"])`. Cada oferta
   segue o fluxo normal: link de afiliado próprio por grupo, legenda, aprovação
   (`REQUIRE_APPROVAL`), fila do Telegram e item do WhatsApp. A resposta traz,
   por oferta e grupo, o post criado ou o motivo. Os limites diários do
   Telegram e do WhatsApp continuam valendo na hora do envio.
   - Na Shopee, o preço é conferido de novo antes de publicar: se subiu desde a
     busca, a oferta não sai ("o preço mudou de R$ X para R$ Y; busque de
     novo"). O Mercado Livre não consulta item por id: sai com o preço da
     busca, e a resposta avisa (`price_note`).
   - Uma oferta sai uma vez só, mesmo pedida em dois pedidos ao mesmo tempo. Se
     nenhum grupo deu certo, ela continua disponível até vencer.

**Como funciona por dentro:** o servidor MCP não tem as chaves da Shopee, do
`ml_service` nem do bot. Ele grava o pedido no banco (`on_demand_request`) e
espera. O agente confere os pedidos a cada 3 segundos, executa e grava o
resultado. Por isso:

- a resposta leva alguns segundos (a busca no ML pode levar mais) e o
  servidor espera até 100 s; o `timeout` do servidor no `config.yaml` é 120;
- com o agente parado, o pedido expira sem fazer nada;
- são no máximo **10 buscas por hora** (o `ml_service` tem limite próprio);
- cada busca e cada publicação ficam no `audit_log`, com o `OPERATOR_ACTOR`.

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

**Testado (2026-11-30, pytest):** o `report.py` (números por nicho, período
anterior, conexão somente leitura, `wakeAgent: false` no período vazio) e o
watchdog ampliado sem repetição. O build da imagem com `report.py` não foi
refeito; o Dockerfile importa os dois scripts no build e falha se faltar algo.

**Não testado (exige suas chaves e o Telegram):**
- o Hermes em si: `setup`, gateway do Telegram, `hermes mcp test`,
  `hermes cron create` e a entrega da mensagem do cron;
- se `tools.include` aceita exatamente os nomes acima. Confira com
  `hermes mcp test agente` e pela lista de ferramentas na conversa.
