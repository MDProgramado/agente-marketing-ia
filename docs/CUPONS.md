# Cupons do canal oficial de afiliados do Mercado Livre

O canal de afiliados do ML no Telegram posta cupons do dia (`🎟️ CODIGO 👉 30% OFF`,
compra mínima, teto do desconto, validade e um link `bit.ly` com os produtos
elegíveis). Com esta função ligada, o agente:

1. recebe cada mensagem nova do canal (serviço `coupon_reader`);
2. lê os cupons da mensagem e grava na tabela `ml_coupon`;
3. abre a lista do `bit.ly` pelo `ml_service` (`GET /lista`), fica com os
   produtos que atingem a compra mínima e cria até
   `COUPON_MAX_POSTS_PER_COUPON` posts com o cupom (os de maior desconto efetivo);
   4. por padrão, esses posts esperam a sua aprovação.

Na legenda, o preço com cupom é **sempre estimativa**, com `~`:

```
🎟 Com o cupom TECHMELI: ~R$ 2.049,00 (R$ 250 OFF)
⏳ Válido só hoje, enquanto durarem os estoques
```

Só entram cupons do canal oficial (o id em `COUPON_CHANNEL_ID`). Post na fila
cujo cupom vence antes de sair é descartado (status `expired`).

## Formato dos posts que o agente entende

O parser fica em `services/ml_coupons.py`; a docstring dele é a referência
completa. Resumo:

| Parte | Formas aceitas |
|---|---|
| Cabeçalho | qualquer emoji (🎟️, 🧴, 💇...) + CÓDIGO (3 a 30 letras maiúsculas/dígitos) + 👉 ou 🚨 + `R$250`, `R$ 300` ou `30%` + `OFF`/`off`, com `*` opcional no fim. O resto da linha pode trazer a compra mínima (`R$ 300 off em compras a partir de R$ 2999`) |
| Compra mínima | `Compra mínima:`, `Compra minima:`, `Compra mín.:`, `Compra mín:`, `Compra min.:`, `Em compras a partir de R$X`, `Compras acima de R$X`; `Sem compra mínima` = 0 |
| Desconto máximo | `Desconto máx:`, `Desconto máx.:`, `Desconto max:`, `Desconto máximo:` |
| Valores | formato brasileiro, com ou sem espaço após `R$` e com ou sem ponto de milhar (`R$2.299`, `R$ 2999`, `R$299,90`) |
| Categoria | texto antes do `\|` numa linha de compra mínima (`Tech \| Compra mínima: R$2.699`) ou a linha curta logo depois do cabeçalho; `Variados` = sem categoria; frases soltas ("Compartilhe!") nunca viram categoria |
| Padrão do post | "compra mínima de R$1 e desconto máximo de R$500" em qualquer linha vale para os cupons sem os próprios valores; sem mínimo nenhum = 0 |
| Validade | `somente hoje`, `até hoje`, `somente em DD.MM`, `somente até DD.MM`, `até DD.MM`, `até DD.MM.AA`, `até DD.MM.AAAA`. DD.MM antes do post = ano seguinte. Sem validade = fim do dia do post |
| Notas de validade | o cupom vai do cabeçalho até a linha em branco ou o `🔗`; linha de validade dentro dele vale só para ele. Nota fora do cupom (depois de linha em branco ou de `🔗`, ou com `*`, `>` ou espaços na frente): com `*`, vale para os cupons marcados com `*`; sem `*`, para os cupons anteriores a ela desde a nota anterior |
| Escopo | "da categoria", "das respectivas categorias", "do site" = categoria; "produtos/itens elegíveis" = elegíveis |
| Link | `🔗` vale para os cupons desde o último `🔗` (mesmo com texto no meio); `🔗` sem cupom pendente é ignorado; só `bit.ly` ou domínio do ML |

## Como a categoria é escolhida nos posts com cupom

Cada produto do cupom recebe uma **categoria** de `config/routing.py` e vai para
os grupos de destino dela ([GRUPOS.md](GRUPOS.md)). A categoria é escolhida
primeiro pelas keywords do título. Se o título não bater em nenhuma categoria
com grupo de destino com canal, o agente pergunta ao LLM (o mesmo usado para
a copy) em **UM lote por cupom**: a lista dessas categorias, com uma descrição
curta e exemplos de cada uma (de `config/routing.py`),
os títulos numerados e a categoria do cupom apenas como dica ("o cupom é da
categoria X, mas a lista pode ter produtos de outros nichos"). O LLM deve
responder SÓ um JSON, ex. `{"1": "saude", "2": "nenhum"}`, usando somente
nichos da lista ou "nenhum". Qualquer resposta fora da lista, JSON quebrado
ou erro/timeout do LLM vira "nenhum" para aquele item, sem derrubar o cupom.
A categoria do cupom NÃO é mais fallback automático de nicho: entra só como
dica no prompt. O resultado fica em cache por `item_id` por 30 dias (tabela
`niche_cache`) para não perguntar de novo ao LLM; no máximo 60 títulos são
enviados por chamada (o resto é ignorado, com aviso no log). Só vai para o
cache o que o LLM respondeu de forma **válida** para o item (um nicho da lista
ou `"nenhum"`): erro/timeout, JSON inválido, item ausente da resposta ou valor
fora da lista ficam sem nicho no ciclo atual e **fora** do cache, para serem
perguntados de novo na próxima rodada. Para limpar o cache depois de ajustar a
classificação, use `scripts/reprocess_coupons.py --limpar-cache-nicho` (ver a
seção 8).

## Por que os posts com cupom não usam o score normal do ML

A página de campanha do ML (onde o `bit.ly` do cupom costuma cair) não traz
nota (`reviews_rating`) nem vendas (`sales`) dos produtos. O score normal do
ML depende desses dados e daria 0-15, barrando tudo. Por isso os posts com
cupom usam um critério próprio: desconto efetivo
(`1 − preço estimado com o cupom / preço de referência`, onde a referência é
o preço anterior quando for maior que o atual, senão o atual) ≥
`COUPON_MIN_EFFECTIVE_DISCOUNT` e, se houver nota, nota ≥ `COUPON_MIN_RATING`
(produto sem nota passa por este critério). Os candidatos são ordenados pelo
desconto efetivo (maior primeiro) e viram até `COUPON_MAX_POSTS_PER_COUPON`
posts por cupom. Cooldown, quase duplicados e aprovação continuam iguais.

Depois de mudar `COUPON_MIN_EFFECTIVE_DISCOUNT` ou `COUPON_MIN_RATING`, os
cupons ainda não processados são reavaliados na próxima rodada da ingestão;
cupons já marcados como verificados (`posts_checked_at`) não são refeitos. Se
uma mudança no parser deixar de ler mensagens antigas do canal, use
`scripts/reprocess_coupons.py` para devolvê-las ao inbox (ver a seção 8).

Validação: `tests/test_ml_coupons_canal.py` roda o parser nas 90 mensagens
reais do canal (`tests/fixtures/ml_canal_cupons.txt`, 24/11 a 04/12/2026):
154 cupons em 62 mensagens, nenhum aviso.

## Arquitetura e isolamento

```
Telegram (canal oficial)
      │  só leitura, conta SECUNDÁRIA
      ▼
coupon_reader (container próprio, perfil "coupons")
      │  inbox/<msg_id>.json   (volume "coupons")
      ▼
agent ── parse ── ml_coupon ── ml_service GET /lista ── posts (aprovação)
```

- O agente **nunca** guarda a sessão do Telegram: as variáveis `TG_*` ficam em
  `.env.coupons`, que só o `coupon_reader` carrega.
- O `coupon_reader` **nunca** acessa o banco nem o token do bot. Ele só grava
  arquivos no volume `coupons`.
- O leitor nunca envia mensagem e nunca entra em chat. Ele só lê o canal
  configurado (texto; mídia é ignorada) e nunca loga a sessão.

Pré-requisito: o `ml_service` rodando e configurado no agente
(`ML_SERVICE_URL`/`ML_SERVICE_TOKEN`, ver [ML_SERVICE.md](ML_SERVICE.md)). Sem
ele, os cupons são gravados, mas nenhum post é criado.

## 1. Conta secundária

Use um número **só para isso**, nunca a sua conta principal. A sessão dá acesso
total à conta; se ela vazar ou for banida, você perde só a secundária.

1. Crie a conta no app do Telegram com o chip secundário.
2. Ative a verificação em duas etapas (Configurações > Privacidade).
3. Entre no canal de afiliados do ML **pelo convite** (o link que o programa
   de afiliados divulga). O leitor não entra em canal sozinho.

## 2. api_id e api_hash (my.telegram.org)

1. Abra <https://my.telegram.org> e entre com o número da conta secundária.
2. Vá em **API development tools** e crie um app (nome e descrição livres;
   plataforma "Other").
3. Anote o **api_id** (número) e o **api_hash**. O api_hash é segredo.

## 3. Login (gera a TG_SESSION), uma vez

Na VPS, na pasta do projeto:

```bash
docker compose --profile coupons build coupon_reader
docker compose --profile coupons run --rm coupon_reader python -m coupon_reader.login
```

O script pede o api_id, o api_hash (não aparece na tela), o telefone (com DDI,
`+55...`), o código que chega no app do Telegram e, se houver, a senha de duas
etapas. No fim, ele imprime a sessão em string.

**A sessão é um segredo:** quem tiver a string entra na conta. Copie-a direto
para o `.env.coupons`, nunca para chat, commit ou print, e limpe a tela
(`clear`) depois.

## 4. Id do canal

Crie o `.env.coupons` a partir do exemplo e preencha `TG_API_ID`,
`TG_API_HASH` e `TG_SESSION`:

```bash
cp .env.coupons.example .env.coupons
chmod 600 .env.coupons
nano .env.coupons
docker compose --profile coupons run --rm coupon_reader python -m coupon_reader.list_channels
```

A saída lista `id<TAB>título` dos canais da conta. Copie o id do canal de
afiliados (número negativo, começa com `-100`) para `COUPON_CHANNEL_ID` no
`.env.coupons`.

## 5. Configuração do agente (.env)

No `.env` do agente (não no `.env.coupons`):

| Variável | Padrão | Para quê |
|---|---|---|
| `COUPONS_ENABLED` | `false` | liga a ingestão, os posts com cupom e os alertas de saúde |
| `COUPON_POLL_MINUTES` | `2` | intervalo de leitura do inbox |
| `COUPON_MAX_POSTS_PER_COUPON` | `2` | posts criados por cupom novo |
| `COUPON_REQUIRE_APPROVAL` | `true` | posts com cupom esperam aprovação |
| `COUPON_MIN_EFFECTIVE_DISCOUNT` | `20` | desconto efetivo mínimo (%), em relação ao preço anterior ou ao atual |
| `COUPON_MIN_RATING` | `4.0` | nota mínima do produto (sem nota = passa por este critério) |
| `COUPONS_DIR` | `data/coupons` | pasta do inbox (no Docker o compose já define `/app/data/coupons`) |

E no `.env.coupons` (só o leitor):

| Variável | Para quê |
|---|---|
| `TG_API_ID`, `TG_API_HASH` | do my.telegram.org |
| `TG_SESSION` | saída do login (segredo) |
| `COUPON_CHANNEL_ID` | id numérico do canal (`list_channels`) |
| `COUPON_BACKFILL` | mensagens antigas lidas ao conectar (padrão 30) |

## 6. Subir

```bash
docker compose --profile coupons up -d
docker compose up -d agent dashboard     # recarrega o .env do agente
docker compose --profile coupons ps      # coupon_reader deve ficar "healthy"
docker compose --profile coupons logs -f coupon_reader
```

Ao conectar pela primeira vez, o leitor lê as últimas 30 mensagens do canal;
numa reconexão, só as posteriores à última gravada. Depois, ele recebe cada
nova na hora e, a cada minuto, busca no canal as mensagens depois da última
gravada (recupera o que chegou durante uma queda de rede). O heartbeat só é
gravado quando essa busca responde, então ele para se o Telegram parar de
responder, mesmo com o processo de pé. Ids já vistos não são
gravados de novo: o leitor guarda o maior id já gravado (`reader_last_id` no
volume), então apagar `failed/` ou limpar `processed/` não traz as mensagens de
volta. Ele reconecta sozinho se a rede cair.

## 7. Aprovar os posts

Com `COUPON_REQUIRE_APPROVAL=true` (padrão), os posts com cupom ficam em
`awaiting_approval`. Pelo bot admin (ver [DEPLOY.md](DEPLOY.md), seção 6.1):

- `/pendentes` lista os posts, com o cupom e a prévia da legenda;
- `/ver <id>` mostra a legenda completa;
- `/aprovar <id>` ou `/rejeitar <id>`.

Confira se o cupom ainda vale e se o produto aparece na lista do `bit.ly`. O
preço com cupom é estimado: o ML pode aplicar o teto ou recusar o cupom
em algum item.

## 8. Alertas de saúde

Com `COUPONS_ENABLED=true`, o `/api/problems` do dashboard, o `get_stats` e
`scripts/health_check.py` avisam:

- **heartbeat do leitor com mais de 15 min**: o `coupon_reader` está parado,
  sem rede, com a sessão encerrada ou fora do canal (o log diz qual:
  "a conta não está no canal", "o Telegram pediu Ns de espera"...);
- **arquivos em `failed/`**: mensagens que o agente não conseguiu ler. Veja o
  log do agente, corrija se for o caso e apague o arquivo
  (`docker compose exec agent ls /app/data/coupons/failed`).

O agente também manda uma mensagem ao admin quando um post tem uma linha com
cara de cabeçalho de cupom (emoji + CÓDIGO + 👉 ou 🚨) que não virou cupom: o
formato do canal pode ter mudado. A mensagem mostra só essas linhas. 🎟️ solto
no texto (avisos de live, desenhos) não gera aviso.

### Reprocessar mensagens antigas

Depois de uma correção no parser, as mensagens que ele não entendia continuam
em `processed/` (lidas, sem cupom) ou `failed/`. Para lê-las de novo:

```bash
docker compose exec agent python scripts/reprocess_coupons.py --dry-run   # só lista
docker compose exec agent python scripts/reprocess_coupons.py             # devolve ao inbox
```

Voltam para `inbox/` as mensagens que têm linha com cara de cabeçalho de cupom
e não geraram nenhum registro em `ml_coupon` (comparando o `source_msg_id`),
desde que o parser atual tire delas pelo menos um cupom que ainda não está no
banco. A ingestão lê essas mensagens na rodada seguinte (até
`COUPON_POLL_MINUTES`). Cupom já vencido entra como `vencido` e não gera post;
o que ainda vale segue o fluxo normal, com aprovação. O script também lista,
sem mover, as mensagens que o parser atual ainda não entende e os arquivos de
`failed/` que nem são JSON legível.

### Limpar o cache de nicho

A classificação de nicho feita pelo LLM fica 30 dias em `niche_cache`. Se você
ajustou a lista de nichos, o prompt ou a validação, apague o cache para os
produtos serem perguntados de novo:

```bash
docker compose exec agent python scripts/reprocess_coupons.py --limpar-cache-nicho --yes
```

Sem `--yes`, o script pede confirmação antes de apagar. Ele apaga **todas** as
linhas de `niche_cache` e mostra quantas foram removidas.

## 9. Se a sessão cair

Sinais: o alerta de heartbeat, o `coupon_reader` "unhealthy" e, no log,
`sessão do Telegram inválida ou encerrada`. O leitor espera 10 min antes de
sair, para não insistir em logins recusados.

1. Veja em **Configurações > Dispositivos** (na conta secundária) se a sessão
   foi encerrada ou se a conta foi limitada.
2. Encerre a sessão antiga, se ainda aparecer.
3. Gere outra: `docker compose --profile coupons run --rm coupon_reader python -m coupon_reader.login`.
4. Troque `TG_SESSION` no `.env.coupons` e rode
   `docker compose --profile coupons up -d --force-recreate coupon_reader`.

Se suspeitar que a sessão vazou, encerre-a em **Dispositivos** na hora: a
string antiga para de funcionar.

## 10. Desligar

```bash
docker compose --profile coupons stop coupon_reader
```

Depois, ponha `COUPONS_ENABLED=false` no `.env` e recrie o agente. Os cupons
já gravados ficam no banco; os posts pendentes continuam na fila e saem
normalmente, menos os de cupom vencido.
