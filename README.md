# Agente de Marketing de Afiliados

[![CI](https://github.com/MDProgramado/agente-marketing-ia/actions/workflows/ci.yml/badge.svg)](https://github.com/MDProgramado/agente-marketing-ia/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

**O problema:** achar promoção de verdade, sem desconto inflado, e publicar no grupo certo, sem repetir a mesma oferta.

Agente assíncrono que descobre ofertas na **Shopee** e no **Mercado Livre**, decide o que vale publicar com regras
determinísticas, gera o link de afiliado e publica nos grupos certos do **Telegram** e do **WhatsApp**. Depois, lê o
relatório de conversões da Shopee e mostra pedidos e comissão por post num dashboard.

O LLM escreve a frase de abertura da legenda e ajuda a classificar produtos de cupom. Preço, desconto, cupom e link
vêm sempre do código.

**Sumário:** [Resultados](#resultados) · [Rodar localmente](#rodar-localmente) · [Arquitetura](#arquitetura) ·
[Fluxos](#fluxos) · [Decisões](#decisões-de-arquitetura) · [Componentes](#componentes) ·
[Configuração](#configuração) · [Operação](#operação) · [Desenvolvimento](#desenvolvimento) · [Documentação](#documentação)

## Resultados

- **Em uso:** publica em 7 grupos do WhatsApp, cada um com cerca de 210 membros. Os números não se somam, porque a
  mesma pessoa pode estar em mais de um grupo.
- **Testes:** 1.236 no agente, 151 no `ml_service` e 33 no `coupon_reader`, todos passando na CI.

## Rodar localmente

**Uma vez só:** com o [Docker](https://docs.docker.com/get-docker/) aberto, copie `.env.example` para `.env` e preencha:

| Variável | O que é |
|---|---|
| `OPENROUTER_API_KEY` | chave do LLM na OpenRouter |
| `TELEGRAM_BOT_TOKEN` | token do bot (@BotFather), admin de cada canal |
| `TELEGRAM_CHANNELS` | JSON numa linha, grupo → canal: `{"grupo_pet":"-100...","grupo_casa":"-100..."}` |
| `SHOPEE_API_APP_ID`, `SHOPEE_API_SECRET` | Open API do programa de afiliados da Shopee |
| `DASHBOARD_PASSWORD` | senha do dashboard (usuário `admin`) |
| `REQUIRE_APPROVAL` | use `true` em testes: nada é publicado sem a sua aprovação |
| `ADMIN_CHAT_ID` | seu chat com o bot, de onde você aprova os posts |

> [!WARNING]
> Com `REQUIRE_APPROVAL=false`, que é o padrão, o agente **publica de verdade** nos canais configurados.

**Daí em diante, um comando:**

```bash
docker compose up -d --build
```

Ele constrói a imagem, sobe o agente, aplica as migrações do banco e, com o agente saudável (cerca de 1 minuto), sobe o
dashboard em **http://localhost:8000**. Os dados ficam num volume do Docker e sobrevivem a reinícios.

| Para | Comando |
|---|---|
| Simular um ciclo, sem gravar posts nem enviar nada | `docker compose run --rm --build agent python main.py --dry-run` |
| Ver os logs | `docker compose logs -f agent` |
| Parar | `docker compose down` |

Não sabe o id do canal? Publique algo nele e rode
`docker compose run --rm agent python scripts/debug_telegram.py`.

## Arquitetura

O núcleo são dois processos, **agente** e **dashboard**, sobre um banco SQLite. O resto é opcional e isolado: cada
integração que guarda uma sessão logada roda em separado, e o agente nunca tem acesso a essa sessão.

```mermaid
flowchart LR
    subgraph fontes["Fontes"]
        SH["Shopee Open API"]
        MLW["Mercado Livre"]
        CAN["Canal de cupons do ML"]
    end
    subgraph nucleo["Núcleo (docker compose up)"]
        AG["agent<br/>main.py"]
        DB[("SQLite<br/>volume data")]
        DA["dashboard<br/>127.0.0.1:8000"]
    end
    subgraph opcionais["Opcionais e isolados"]
        MS["ml_service<br/>Chrome logado"]
        CR["coupon_reader<br/>sessão do Telegram"]
        WA["waha<br/>sessão do WhatsApp"]
        HE["hermes<br/>operador via MCP"]
    end
    SH <--> AG
    MLW <--> MS
    MS <-->|"HTTP + Bearer"| AG
    CAN --> CR
    CR -->|"arquivos JSON"| AG
    AG <--> DB
    DB --> DA
    HE <-->|"8 ferramentas"| DB
    AG --> LLM["LLM (OpenRouter)"]
    AG --> TG["Canais do Telegram"]
    AG --> WA
    WA --> WG["Grupos do WhatsApp"]
    ADM["Admin"] <-->|"comandos do bot"| AG
```

| Serviço | Quando sobe | Guarda | Não tem acesso a |
|---|---|---|---|
| `agent` | sempre | chaves das APIs, token do bot | sessões do ML, do Telegram e do WhatsApp |
| `dashboard` | sempre | a própria senha | chaves de API e token do bot |
| `coupon_reader` | `--profile coupons` | sessão de uma conta secundária do Telegram | banco e token do bot |
| `waha` | `--profile waha` | sessão do WhatsApp | variáveis do agente |
| `hermes` | `--profile hermes` | token do bot dele e chave do LLM dele | chaves da Shopee e da OpenRouter do agente |
| `ml_service` | fora do Docker, na VPS | Chrome logado no ML | banco e chaves do agente |

## Fluxos

### 1. Da busca à publicação

```mermaid
flowchart TD
    A["Ciclo a cada CYCLE_INTERVAL_HOURS"] --> B["Grupos sem busca há 6 h e os mais atrasados<br/>na meta primeiro; buscas do grupo e das<br/>categorias dele, em rodízio"]
    B --> C["Busca em lote: keyword na Shopee<br/>ou categoria no ML"]
    C --> D["Grava o preço do dia<br/>no histórico próprio"]
    D --> F["Filtros, categoria pelo título<br/>e grupos de destino"]
    F --> S[("Estoque: candidatas<br/>por grupo, por 24 h")]
    S --> P["Laço do estoque: intervalo para<br/>bater a meta na janela"]
    P --> G{"Melhor candidata ainda vale?<br/>dedup, quase duplicado, preço"}
    G -->|"não"| X["Descarta e testa a próxima"]
    G -->|"sim"| H["Link de afiliado próprio do grupo"]
    H --> I["LLM escreve a frase<br/>o código monta a legenda"]
    I --> J{"REQUIRE_APPROVAL?"}
    J -->|"sim"| K["Espera /aprovar"]
    J -->|"não"| L["Fila"]
    K --> L
    L --> M["Scheduler: janela, cota<br/>e intervalo por canal"]
    M --> N["Telegram"]
    L --> O["WhatsApp: lote para o admin<br/>ou mensagem no grupo"]
```

### 2. Outras entradas

Todas passam pelo mesmo caminho de link, legenda, aprovação e fila.

| Entrada | Como funciona |
|---|---|
| **`/ml`** | o admin envia título, preço, foto e link da Barra de Afiliados do ML pelo bot |
| **Relâmpago** | pista com prioridade e cota própria; o post expira junto com a oferta. Pronta, mas inativa: nenhum dos dois marketplaces informa hoje quais ofertas são relâmpago |
| **Watchlist** | de madrugada, consulta de novo o preço de itens já vistos e aproveita as quedas reais |
| **Cupons do ML** | o `coupon_reader` grava as mensagens do canal oficial; o agente lê os cupons, busca os produtos elegíveis no `ml_service` e cria posts com o preço **estimado** (`~`), que por padrão esperam aprovação |

### 3. Roteamento por grupo

O mapa fica em [`config/routing.py`](config/routing.py). Uma **categoria** diz o que buscar; um **grupo** é o destino. O
título refina o destino: um tênis masculino achado na categoria de moda vai para o Promo Deles. Cada grupo também tem
buscas próprias (`GROUP_SEARCHES`), que o estoque alterna com as das categorias; um título claramente de pet ou de bebê
achado nelas vai para o grupo desse público (docs/GRUPOS.md).

| Grupo | Nome público |
|---|---|
| `grupo_mulher` | Promo Delas |
| `grupo_homem` | Promo Deles |
| `grupo_casa` | Promo da Casa |
| `grupo_pet` | Promo dos Pets |
| `grupo_eletrodomesticos` | Promo dos Eletrodomésticos |
| `grupo_tecnologia` | Achadinhos do Mundo Tec |
| `grupo_maternidade_auto` | Promo dos Babys |

Uma oferta pode ir a mais de um grupo. Cada grupo recebe o próprio post e o próprio link, e o controle de repetição
também é por grupo. Detalhes em [docs/GRUPOS.md](docs/GRUPOS.md).

### 4. Da publicação à comissão

```mermaid
sequenceDiagram
    participant A as Agente
    participant S as Shopee
    participant G as Grupo
    participant D as Dashboard
    A->>S: pede link curto com sub_ids tg, pet, p42
    S-->>A: link do post 42
    A->>G: publica o post 42
    G->>S: cliente compra pelo link
    loop a cada METRICS_INTERVAL_HOURS
        A->>S: conversionReport
        S-->>A: pedidos com o sub_id p42
    end
    A->>D: pedidos e comissão do post 42 (pelo banco)
```

A atribuição vale para a Shopee. O relatório não informa cliques.

### 5. Ciclo de vida de um post

```mermaid
stateDiagram-v2
    [*] --> draft
    draft --> awaiting_approval: com aprovação
    draft --> pending: sem aprovação
    awaiting_approval --> pending: aprovado
    awaiting_approval --> rejected: rejeitado
    pending --> sending: reivindicado pelo scheduler
    awaiting_approval --> expired: prazo vencido
    pending --> expired: prazo vencido
    sending --> published: enviado
    sending --> failed: com certeza não saiu
    sending --> unknown: pode ter saído
    published --> [*]
```

`unknown` nunca é reenviado sozinho.

## Decisões de arquitetura

| Decisão | Por quê | O que custa |
|---|---|---|
| **Regras decidem, o LLM não.** Score, preço, cupom e link são código; a frase do LLM é sanitizada (sem links, valores ou percentuais) | um modelo não pode inventar desconto, e a mesma oferta recebe sempre a mesma nota | textos menos variados |
| **Envio no máximo uma vez.** O post vira `sending` no banco antes do envio; resultado incerto vira `unknown` | repetir a mesma oferta no grupo é pior do que perder um post | alguns posts podem se perder |
| **"De/por" só com queda real.** A referência é a mediana do histórico próprio, sem os dias recentes; o "preço original" do marketplace nunca é usado como "de" | o preço de lista costuma ser inflado | exige alguns dias de histórico até aparecer |
| **Sessões logadas em processos separados.** Chrome do ML, conta do Telegram e WhatsApp ficam fora do agente | se o agente for comprometido, essas contas não vão junto | mais serviços para operar |
| **SQLite em modo WAL.** Um arquivo, sem servidor de banco | poucos processos no mesmo host; backup e deploy simples | não escala para várias máquinas |
| **Adapters e sinks.** Cada marketplace vira uma `Offer`; cada destino implementa um envio | acrescentar loja ou canal sem mexer no núcleo | uma camada a mais |
| **Roteamento declarativo.** Categorias, grupos e refinos num só arquivo; o LLM só classifica produto de cupom sem categoria clara | previsível, testável e revisável em PR | títulos ambíguos às vezes vão para o grupo errado |
| **Um link por grupo e destino.** O `sub_id` leva destino, grupo e post | mede qual grupo vende | mais chamadas à API de links |
| **WhatsApp assistido por padrão.** O modo automático (WAHA) é opcional, com limites, aquecimento e kill switch | automação não oficial viola os termos do WhatsApp e pode banir o número | o modo padrão exige colar os lotes à mão |
| **Operador com poucas ferramentas.** O servidor MCP expõe 8 ações validadas e auditadas; as que buscam e publicam são executadas pelo agente | um LLM operador não recebe acesso livre pelo MCP | ações novas exigem código |
| **Dependências travadas com hash.** A imagem instala só do `requirements.lock` | build reproduzível; pacote adulterado é recusado | atualizar exige regenerar o lock |

## Componentes

| Caminho | Responsabilidade |
|---|---|
| [`main.py`](main.py) | entrada; `--dry-run` simula um ciclo |
| [`config/`](config/) | configuração validada ao iniciar (`settings.py`) e mapa de categorias e grupos (`routing.py`) |
| [`core/agent.py`](core/agent.py) | orquestra o ciclo, o `/ml`, a pista relâmpago e os jobs |
| [`core/stock.py`](core/stock.py) | estoque por grupo: busca em lote e publica aos poucos, para bater a meta de cada grupo |
| [`core/scheduler.py`](core/scheduler.py) | publica no Telegram com cota, intervalo, janela e pausa |
| [`core/window.py`](core/window.py) | janela de postagem e dia local (também usada pelo MCP do Hermes) |
| [`core/watchlist.py`](core/watchlist.py), [`core/metrics.py`](core/metrics.py), [`core/health.py`](core/health.py) | preços diários, comissões e alertas |
| [`core/coupon_ingest.py`](core/coupon_ingest.py), [`core/coupon_job.py`](core/coupon_job.py) | mensagens de cupom → cupons → posts |
| [`core/admin_bot.py`](core/admin_bot.py), [`core/operator.py`](core/operator.py) | comandos do admin e operações compartilhadas com o MCP |
| [`services/`](services/) | clientes de API, score, histórico de preço, quase duplicados e legendas |
| [`services/marketplaces/`](services/marketplaces/) | adapters da Shopee e do Mercado Livre |
| [`services/sinks/`](services/sinks/) | entrega no Telegram, na fila do WhatsApp e nos grupos do WhatsApp |
| [`models/`](models/) | tabelas, `Offer` e migrações versionadas |
| [`dashboard/`](dashboard/) | painel FastAPI com senha |
| [`ml_service/`](ml_service/), [`coupon_reader/`](coupon_reader/) | serviços isolados do Mercado Livre e dos cupons |
| [`mcp_server/`](mcp_server/), [`hermes/`](hermes/) | servidor MCP e imagem do operador |

## Configuração

Todas as variáveis, comentadas, estão em [`.env.example`](.env.example). As que mais mudam o comportamento:

| Variável | Padrão | Efeito |
|---|---|---|
| `REQUIRE_APPROVAL` | `false` | posts esperam aprovação |
| `CYCLE_INTERVAL_HOURS` | `6` | intervalo entre buscas |
| `MIN_SCORE` | `75` | nota mínima, de 0 a 100 |
| `MAX_POSTS_PER_CHANNEL_PER_DAY` | `8` | cota diária por canal |
| `PUBLISH_START_HOUR`, `PUBLISH_END_HOUR` | `8`, `23` | janela de publicação (Telegram, estoque e WhatsApp; `POSTING_HOURS_*` ainda vale) |
| `WHATSAPP_BATCH_SIZE`, `WHATSAPP_HIGHLIGHTS_PER_DAY` | `5`, `3` | ofertas por mensagem de lote no grupo do WhatsApp e destaques do dia com foto (docs/WHATSAPP.md) |
| `LEGENDA_MODO` | `llm` | `template` monta a legenda sem LLM (título, preço, desconto, nota e link) |
| `CICLO_MODO` | `estoque` | `estoque` busca em lote e publica aos poucos; `direto` publica na hora (docs/GRUPOS.md) |
| `TELEGRAM_TARGET_PER_GROUP_PER_DAY` | `30` | meta de posts por grupo por dia |
| `SEARCHES_PER_CYCLE`, `MAX_SEARCHES_PER_CYCLE` | `4`, `16` | buscas por grupo e no ciclo inteiro (as próprias do grupo, `GROUP_SEARCHES`, alternam com as das categorias) |
| `GROUP_MAX_HOURS_WITHOUT_SEARCH` | `6` | grupo sem busca há mais de N horas passa na frente no ciclo |
| `REPOST_COOLDOWN_DAYS` | `14` | dias sem repetir um produto no grupo, salvo queda real |
| `DISCOVERY_SOURCES` | `shopee` | fontes em rodízio; `mercadolivre` exige o `ml_service` |
| `WHATSAPP_ENABLED`, `WHATSAPP_MODE` | `false`, `fila` | liga a fila assistida; o modo `waha` envia direto aos grupos |
| `COUPONS_ENABLED` | `false` | cupons do canal oficial do ML |

Os serviços opcionais usam arquivos próprios (`.env.coupons`, `.env.waha`), que o agente não carrega. Nenhum `.env` vai
para o repositório.

## Operação

**Pelo bot do Telegram**, só no chat do `ADMIN_CHAT_ID`:

| Comando | Faz |
|---|---|
| `/pendentes`, `/ver <id>` | lista e mostra posts |
| `/aprovar <id>`, `/rejeitar <id>`, `/aprovar_todos` | decide o que sai |
| `/ml <categoria ou grupo> \| <título> \| <preço> \| <link>` | cria uma oferta do Mercado Livre (envie junto com a foto) |
| `/cupons`, `/cupom_ok <id>`, `/cupom_no <id>` | revisa cupons |
| `/lotes`, `/feito <lote>` | controla os lotes do WhatsApp |
| `/wa_status`, `/wa_off`, `/wa_on` | kill switch do WhatsApp, no modo `waha` |
| `/ajuda` | lista todos os comandos |

**Pelo dashboard:** posts, métricas por grupo e problemas.

**Em produção:** o passo a passo com HTTPS, backup e rotação de chaves está em [docs/DEPLOY.md](docs/DEPLOY.md). O
dashboard só escuta em `127.0.0.1`: exponha-o por um proxy com HTTPS.

## Desenvolvimento

Com Python 3.12 e, de preferência, um ambiente virtual. A instalação é em dois comandos, como na CI: o lock exige
hash em todos os pacotes, e o `requirements-dev.txt` não tem hash.

```bash
pip install --require-hashes -r requirements.lock
pip install -r requirements-dev.txt
ruff check .
pytest
python -c "import main"
```

Os testes simulam as APIs e usam valores falsos: não precisam de `.env`. O CI roda lint, testes do agente, do
`ml_service` e do `coupon_reader`, e procura segredos nos commits. As regras para contribuir estão em
[AGENTS.md](AGENTS.md).

## Documentação

| Documento | Assunto |
|---|---|
| [VISAO_GERAL](docs/VISAO_GERAL.md) | resumo de todas as partes do sistema |
| [GRUPOS](docs/GRUPOS.md) | categorias, grupos, refino pelo título e dedup |
| [DEPLOY](docs/DEPLOY.md), [RENDER](docs/RENDER.md) | VPS e Render |
| [WHATSAPP](docs/WHATSAPP.md) | fila assistida, WAHA, riscos e limites |
| [MERCADOLIVRE](docs/MERCADOLIVRE.md), [ML_SERVICE](docs/ML_SERVICE.md) | `/ml` e o serviço automático |
| [CUPONS](docs/CUPONS.md) | leitura do canal e posts com cupom |
| [HERMES](docs/HERMES.md) | operador via MCP e relatórios |
| [DEDUP](docs/DEDUP.md) | regra de quase duplicados |
