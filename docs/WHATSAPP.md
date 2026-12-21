# WhatsApp

Dois modos, escolhidos por `WHATSAPP_MODE` no `.env`:

| | `fila` (padrão) | `waha` |
|---|---|---|
| O que faz | monta lotes e manda para **você** no Telegram; você cola no Canal | manda as ofertas a **cada grupo de destino** delas ([GRUPOS.md](GRUPOS.md)), em lotes de texto e com os destaques do dia sozinhos, com foto |
| Quem posta | você | o agente, pelo WAHA |
| Risco de ban | nenhum | **existe** (não oficial) |
| Liga com | `WHATSAPP_ENABLED=true` | `WHATSAPP_MODE=waha` (dispensa `WHATSAPP_ENABLED`) |

Nos dois modos cada oferta ganha **link curto próprio** (sub_ids
`wa-<nicho>-p<id>`): o relatório da Shopee separa as vendas do WhatsApp das do
Telegram (no dashboard, `wa:<nicho>`).

Ao trocar de modo, o que já estava na fila não migra: posts de grupo não
enviados expiram em `WHATSAPP_ITEM_TTL_HOURS`.

## 1. Modo `fila` (assistido)

```
ADMIN_CHAT_ID=123456789        # seu chat privado com o bot (scripts/debug_telegram.py)
WHATSAPP_ENABLED=true
WHATSAPP_DIGEST_SIZE=4         # ofertas por lote (1 a 6)
WHATSAPP_DIGEST_HOURS=9,13,19  # horas locais em que os lotes fecham
```

1. Cada oferta agendada para o Telegram entra também na fila do WhatsApp.
2. Nos horários de `WHATSAPP_DIGEST_HOURS`, fecha no máximo um lote por nicho,
   com título e rodapé fixos.
3. O bot te manda o lote num bloco copiável (toque para copiar) e as imagens
   logo abaixo.
4. Depois de postar, responda ao bot: `/feito <número do lote>`. O dashboard
   mostra o que falta postar; `/lotes` lista os pendentes.

## 2. Modo `waha` (grupos por nicho)

```
agent ──HTTP + X-Api-Key──▶ waha (container, motor GOWS) ──▶ grupos
```

A sessão do WhatsApp fica **só** no container do WAHA
([waha.devlike.pro](https://waha.devlike.pro)); o agente só tem a chave da API.
O WAHA não abre porta para a internet: o painel fica em `127.0.0.1:3000` na
VPS, acessado por túnel SSH.

### Riscos

> ⚠️ Automação não oficial **viola os termos do WhatsApp** e pode **banir o
> número**, sem aviso e sem volta.

- Use um **número dedicado**, nunca o seu pessoal.
- Poste só em **grupos seus**, com membros que **entraram por vontade própria**
  (link de convite). Nunca adicione pessoas.
- Número novo: use o celular normalmente por alguns dias antes e ligue o
  **aquecimento**.
- Deixe na descrição do grupo que os links são de afiliado: a mensagem avulsa
  não leva o rodapé dos lotes.

### Limites e aquecimento

| Variável | Padrão | O que limita |
|---|---|---|
| `WHATSAPP_MAX_PER_GROUP_PER_DAY` | 6 | mensagens por grupo por dia |
| `WHATSAPP_MAX_PER_DAY` | 30 | mensagens por dia, somando os grupos |
| `WHATSAPP_MIN_MINUTES_PER_GROUP` | 30 | intervalo no mesmo grupo |
| `WHATSAPP_MIN_SECONDS_BETWEEN` | 180 | intervalo entre quaisquer dois envios, com variação de ±30% |
| `WHATSAPP_ITEM_TTL_HOURS` | 24 | post parado há mais tempo expira |
| `WHATSAPP_WARMUP_START` | vazio | data (AAAA-MM-DD) em que o número começou a enviar |
| `WHATSAPP_BATCH_SIZE` | 5 | ofertas por mensagem de lote (1 = uma oferta por mensagem, com foto) |
| `WHATSAPP_HIGHLIGHTS_PER_DAY` | 3 | destaques do dia por grupo, que saem sozinhos com foto |

Também vale a janela `PUBLISH_START_HOUR`/`PUBLISH_END_HOUR`. Com `WHATSAPP_WARMUP_START`, vale
sempre o **menor** entre o configurado e:

| Dias desde o início | Por grupo por dia | Total por dia |
|---|---|---|
| até 7 | 2 | 8 |
| 8 a 14 | 4 | 16 |
| depois | o configurado | o configurado |

O envio tem laço próprio, independente do Telegram: a cada
`WHATSAPP_TICK_SECONDS` (30 s) sai no máximo **uma** mensagem, se os limites
deixarem. Se o seu `.env` já tinha `WHATSAPP_MIN_SECONDS_BETWEEN` ou
`WHATSAPP_TICK_SECONDS` (do antigo envio com Baileys), os valores antigos
continuam valendo: confira.

### Lote e destaques

Com `WHATSAPP_BATCH_SIZE` acima de 1 (padrão 5), as ofertas prontas do mesmo
grupo saem juntas numa mensagem de texto:

```
🔥 *Promo dos Pets* — ofertas da tarde

1️⃣ *Fonte Para Gato Elétrica 2L* · R$ 89,90 · 40% off
👉 https://s.shopee.com.br/...
2️⃣ ...

_Links de afiliado: ..._
```

- Cada oferta tem o link curto próprio do WhatsApp (sub_id `wa`), e o rodapé
  é o `WHATSAPP_DIGEST_FOOTER`.
- **Um lote conta como uma mensagem** nos limites (`WHATSAPP_MAX_PER_GROUP_PER_DAY`
  etc.). Cada destaque e cada oferta que sai sozinha também é uma mensagem. Com
  os padrões (6 mensagens por grupo, 3 destaques e lotes de 5), cabem até
  3 + 3 × 5 = 18 ofertas por grupo por dia; com `WHATSAPP_HIGHLIGHTS_PER_DAY=0`,
  até 30.
- **Sozinhas, sem esperar o lote:** `/ml`, ofertas com cupom do canal do ML e
  relâmpago saem como antes do lote, uma por mensagem, com foto, assim que o
  grupo pode receber. Elas contam nos limites, mas não gastam destaque.
- Lote incompleto espera juntar N ofertas. Ele só sai incompleto na última
  meia hora da janela (ou no último `WHATSAPP_MIN_MINUTES_PER_GROUP`, se for
  maior) ou quando o item mais antigo está a 1 h de expirar.
- **Destaques:** até `WHATSAPP_HIGHLIGHTS_PER_DAY` (3) por grupo por dia, a
  oferta pronta de maior score sai sozinha, com foto, como no modo de uma
  oferta por mensagem. Para isso, ela precisa estar entre as 3 de maior score
  do grupo no dia até agora (fila do WhatsApp e estoque).
- Todos os itens do lote são marcados `sending` antes do envio e terminam
  juntos: `published`, `failed` ou `unknown`. Um lote incerto nunca é
  reenviado, e o bot avisa com os números dos itens.

### Quanto volume mandar

O WhatsApp recebe as ofertas que saem no Telegram: cada post do Telegram vira
um item na fila do grupo do WhatsApp. Ele não passa do Telegram; as variáveis
abaixo decidem como esses itens saem. O cálculo usa a janela padrão de 15 h
(`PUBLISH_START_HOUR=8`, `PUBLISH_END_HOUR=23`) e os 7 grupos.

| Objetivo | `BATCH_SIZE` | `HIGHLIGHTS_PER_DAY` | `MAX_PER_GROUP_PER_DAY` | `MAX_PER_DAY` | `MIN_MINUTES_PER_GROUP` | `MIN_SECONDS_BETWEEN` | Ofertas por grupo | Mensagens por dia (total) |
|---|---|---|---|---|---|---|---|---|
| 30 ofertas em lotes | 10 | 0 | 3 | 21 | 30 | 180 | 30 | 21 |
| 60 ofertas em lotes | 10 | 0 | 6 | 42 | 30 | 180 | 60 | 42 |
| Igual ao Telegram, devagar | 1 | 0 | 15 | 105 | 60 | 180 | 15 | 105 |
| Igual ao Telegram | 1 | 0 | 30 | 210 | 30 | 120 | 30 | 210 |

Todas as variáveis da tabela começam com `WHATSAPP_`. Durante o aquecimento
(`WHATSAPP_WARMUP_START`), os tetos dele valem por cima da tabela (seção
"Limites e aquecimento"). Depois de mudar o `.env`, rode
`docker compose up -d agent dashboard` e confira os limites com `/wa_status`.

**O risco vem do número de mensagens, não de ofertas.** O WAHA não é oficial,
e muitas mensagens parecidas, com link, o dia inteiro, é o padrão que o
WhatsApp detecta e bane. Os lotes mandam as mesmas ofertas em bem menos
mensagens; são o caminho mais seguro para muito volume.

**Igual ao Telegram** (`WHATSAPP_BATCH_SIZE=1`): cada oferta sai numa mensagem
própria, com foto, nome e preço, como nos canais do Telegram. São 210
mensagens por dia, 5 vezes mais que os 42 da linha de 60 ofertas em lotes.
`WHATSAPP_MIN_SECONDS_BETWEEN=120` é necessário para caberem os 14 envios por
hora: com 180 s e a variação de ±30%, cabem uns 20 por hora, e os envios
atrasam. Se o número for banido, os grupos e os membros vão junto.

Para chegar lá:

1. Comece pela linha "devagar": 1 oferta por hora por grupo.
2. Fique 1 ou 2 semanas nela, olhando o `/wa_status`.
3. Com a sessão estável (`WORKING`, sem erros de envio nem quedas), passe
   para 30 min.
4. Se aparecer erro de envio, o kill switch desligar ou a sessão cair, volte
   aos lotes.

**O Telegram também precisa chegar lá.** Para 60 ofertas por grupo, o
Telegram precisa de 1 post a cada 15 min:

```env
TELEGRAM_TARGET_PER_GROUP_PER_DAY=60
MIN_MINUTES_BETWEEN_POSTS=14
SCHEDULER_INTERVAL_SECONDS=60
```

- `MIN_MINUTES_BETWEEN_POSTS=30` deixa no máximo 30 posts por grupo.
- Com `SCHEDULER_INTERVAL_SECONDS=600`, o scheduler publica de 10 em 10 min,
  e o intervalo real vira 20 min.

Ao subir, o agente avisa no log se a meta não cabe ("Meta de ... inalcançável").

### Como um post sai

- Grupo de destino sem id em `WHATSAPP_GROUPS`: a oferta vai só para o Telegram.
- Post esperando `/aprovar`: a mensagem do grupo espera junto. Rejeitou ou
  expirou, as duas são canceladas.
- Cupom vencido antes do envio: a mensagem é cancelada.
- Foto mandada no `/ml`: o agente baixa do Telegram (até 5 MB) e entrega ao WAHA.
  Se não der, a mensagem sai só com o texto.
- Ao parar o agente (`docker compose stop`, atualização), a mensagem que está
  saindo termina e as outras ficam na fila.
- **Nunca reenvia.** Se não der para saber se saiu (queda no meio, timeout), o
  post vira `unknown` e o bot te avisa.

### Ligar

**1. Chaves.** Na VPS, na pasta do projeto:

```bash
cp .env.waha.example .env.waha && chmod 600 .env.waha
CHAVE=$(openssl rand -hex 32)
HASH=$(printf %s "$CHAVE" | sha512sum | cut -d' ' -f1)
sed -i "s/^WAHA_API_KEY=.*/WAHA_API_KEY=sha512:$HASH/" .env.waha
sed -i "s/^WAHA_DASHBOARD_USERNAME=.*/WAHA_DASHBOARD_USERNAME=admin/; s/^WHATSAPP_SWAGGER_USERNAME=.*/WHATSAPP_SWAGGER_USERNAME=admin/" .env.waha
sed -i "s/^WAHA_DASHBOARD_PASSWORD=.*/WAHA_DASHBOARD_PASSWORD=$(openssl rand -hex 16)/; s/^WHATSAPP_SWAGGER_PASSWORD=.*/WHATSAPP_SWAGGER_PASSWORD=$(openssl rand -hex 16)/" .env.waha
echo "WAHA_API_KEY=$CHAVE" >> .env   # o agente usa a chave em texto; o WAHA, só o hash
```

Preencha todas as variáveis do `.env.waha`: o que faltar, o WAHA sorteia e
imprime no log.

**2. Suba o WAHA** (VPS ARM: troque a imagem no `docker-compose.yml` por
`devlikeapro/waha:gows-arm-2026.11.1`):

```bash
docker compose --profile waha up -d waha
docker compose ps waha          # "healthy" em ~1 min
```

**3. Login por QR.** No **seu computador**, abra o túnel e deixe-o aberto:

```bash
ssh -N -L 3000:127.0.0.1:3000 usuario@IP_DA_VPS
```

Abra <http://localhost:3000/dashboard> e entre com o usuário e a senha do painel
(`.env.waha`). Se o painel pedir a chave da API, é a `WAHA_API_KEY` do `.env` do
agente (em texto, não o hash). Inicie a sessão **`default`** e leia o QR no
celular do número dedicado: WhatsApp → Aparelhos conectados. O status tem que
chegar a `WORKING`.

**4. Grupos.** Crie um grupo do WhatsApp por grupo de destino (`grupo_pet`, …) com o número dedicado (ou coloque-o como
admin, se só admins postam). Recrie o agente para ler a chave e liste os ids:

```bash
docker compose up -d --build agent
docker compose exec agent python scripts/waha_groups.py
```

**5. `.env` do agente:**

```
ADMIN_CHAT_ID=123456789
WHATSAPP_MODE=waha
WHATSAPP_GROUPS={"pet":"120363000000000001@g.us","tecnologia":"120363000000000002@g.us"}
WHATSAPP_WARMUP_START=2026-12-08
```

```bash
docker compose up -d
```

Se usa o Hermes, ponha também `WHATSAPP_MODE: "waha"` no `env:` do `config.yaml`
dele, para o `get_stats` trazer os alertas.

### Comandos do bot

| Comando | O que faz |
|---|---|
| `/wa_status` | sessão, enviados hoje por grupo, limites de hoje (com o aquecimento) e fila |
| `/wa_off [motivo]` | liga o kill switch: nada mais é enviado |
| `/wa_on` | remove o kill switch e zera os erros |

`pause_channel` (Hermes) pausa só o Telegram; para o WhatsApp, use `/wa_off`.

### Kill switch

Liga sozinho, te avisa uma vez e **só sai com `/wa_on`** (sobrevive a reinícios):

- na hora, se a sessão não estiver `WORKING` quando houver algo a enviar, ou se
  a chave da API estiver errada;
- depois de **3 erros seguidos**. WAHA fora do ar e sessão `STARTING` contam
  aqui, no máximo um erro a cada 5 min: só desligam depois de uns 10 min, para
  um reinício da VPS não desligar tudo.

O health check (dashboard e Hermes) alerta com o kill switch ligado, a sessão
caída ou mais de 24 h sem envio com posts na fila.

### Sessão caiu

1. `/wa_status` no bot: veja o motivo e o status da sessão.
2. Abra o WhatsApp **no celular**. Aviso de conta banida ou restrita? Não insista
   nem pareie de novo: deixe em `/wa_off` (ou volte a `WHATSAPP_MODE=fila`).
3. Senão, abra o túnel e o painel:

   | Status | O que fazer |
   |---|---|
   | `SCAN_QR_CODE` | leia o QR de novo |
   | `PASSKEY_REQUIRED`, `PASSKEY_CONFIRMATION_REQUIRED` | confirme no celular |
   | `STOPPED` | Start |
   | `FAILED` | Restart; se voltar a falhar, Logout e Start (novo QR) |
   | `erro (sem_conexao)` | o container caiu: `docker compose --profile waha up -d waha` e `docker compose logs --tail 50 waha` |
   | `erro (401)` | a chave do `.env` não bate com o hash do `.env.waha` |
   | `erro (404)` | não existe sessão com o nome de `WAHA_SESSION` (`default`) |

   Container reiniciando sozinho? Confira se faltou memória:
   `docker inspect -f '{{.State.OOMKilled}}' $(docker compose ps -aq waha)`. Se
   der `true`, aumente o `mem_limit` (300m) no `docker-compose.yml`.
4. Com a sessão em `WORKING`, mande `/wa_on`.

Para desparear de vez: Logout no painel, depois
`docker compose --profile waha rm -sf waha` e apague o volume `waha_sessions`.

## Saindo do antigo envio com Baileys

O serviço `whatsapp` (Baileys) foi removido. Com `WHATSAPP_AUTO=true` ainda no
`.env`, o agente sobe e só avisa no log. Para limpar:

1. No celular: WhatsApp → Aparelhos conectados → desconecte o aparelho antigo.
2. Na VPS, depois de atualizar o código e recriar o agente
   (`docker compose up -d --build`):
   ```bash
   docker ps -aq --filter label=com.docker.compose.service=whatsapp | xargs -r docker rm -f
   docker volume ls -q | grep -E '_wa_(auth|exchange)$'          # confira a lista
   docker volume ls -q | grep -E '_wa_(auth|exchange)$' | xargs -r docker volume rm
   ```
3. Apague do `.env`: `WHATSAPP_AUTO`, `WHATSAPP_TARGET_JID`,
   `WHATSAPP_MAX_MESSAGES_PER_DAY`, `WHATSAPP_MAX_RECONNECTS`, `LOG_LEVEL` e
   `WA_DIR`.

## O que não foi testado

Nenhum envio real foi feito no desenvolvimento. Estão testados, com mocks, o
cliente, os limites, o aquecimento, a aprovação e o kill switch. Só dá para
verificar com o número real: o login, o formato da lista de grupos no GOWS, o
envio da foto e se 300 MB de memória bastam.
