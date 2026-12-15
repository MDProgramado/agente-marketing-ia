# Mercado Livre automático (`ml_service`)

O Mercado Livre não tem API de afiliado. O `ml_service` é um serviço separado,
na mesma VPS do agente, que usa um **Google Chrome logado na sua conta de
afiliado** para:

- buscar ofertas (lista de busca ou página de ofertas do ML);
- gerar o link curto `meli.la` pelo botão da **Barra de Afiliados oficial**.

O agente não muda de regra: o link continua sendo o da Barra de Afiliados e
passa pelo mesmo `validate_link` do `/ml`. O `/ml` manual continua valendo,
com ou sem o serviço (ver [MERCADOLIVRE.md](MERCADOLIVRE.md)).

> **Antes de ligar:** declare os canais do Telegram (e do WhatsApp) na Central
> de Afiliados do ML, como no modo manual.

## 1. Arquitetura

```
┌──────────── VPS ──────────────────────────────────────────────────────────┐
│                                                                           │
│  xvfb.service        tela virtual :99 (sem monitor)                       │
│      │                                                                    │
│  chrome-cdp.service  Google Chrome logado, perfil /opt/ml-afiliado/       │
│      │               chrome-perfil, CDP só em 127.0.0.1:9222              │
│      │ CDP                                                                │
│  ml-service.service  uvicorn ml_service.app:app em 172.17.0.1:8100        │
│      ▲               (Bearer obrigatório; uma conexão CDP; lock;          │
│      │                intervalo mínimo e limite de links por hora)        │
│      │ HTTP + Bearer                                                      │
│  docker compose      agent ── ML_SERVICE_URL=http://host.docker.internal:8100
│                      dashboard (só lê os contadores de erro)              │
└───────────────────────────────────────────────────────────────────────────┘
```

- **Só o `ml_service` fala com o CDP.** O agente nunca acessa o Chrome; ele só
  chama o serviço por HTTP (`services/marketplaces/mercadolivre.py`).
- O CDP escuta só em `127.0.0.1`: quem tem a porta 9222 controla a sua conta
  do ML. Nunca a exponha.
- O serviço escuta em `172.17.0.1` (a ponte `docker0`): os containers chegam
  nele por `host.docker.internal`, a internet não.
- O serviço roda **fora** do Docker, com venv próprio
  (`ml_service/requirements.lock`). A imagem do agente não ganha Playwright
  nem Chrome.

Rotas (todas exigem `Authorization: Bearer <ML_SERVICE_TOKEN>`):

| Rota | O que faz |
|---|---|
| `GET /health` | `{"cdp": true, "logado": true}` |
| `GET /ofertas?termo=...` ou `?tipo=todas\|relampago\|imbativeis&categoria=...` | `{"ofertas": [...]}`; também `paginas` (1-3), `limite` (1-100) e `full=true` (só Full: `shipping=fulfillment`; o agente busca as categorias assim) |
| `POST /link` `{"url": "https://www.mercadolivre.com.br/...MLB..."}` | `{"link": "https://meli.la/..."}` |
| `GET /lista?url=...&limite=1-100` | `{"url_final": ..., "ofertas": [...]}`: 1ª página de uma lista do ML (link `bit.ly` de cupom ou URL do ML). O `bit.ly` é resolvido pelo httpx, salto a salto, só para `bit.ly`/ML; a aba só abre o ML e precisa terminar no ML (senão 400 `url_invalida`, sem ler o conteúdo) |

Erros sempre como `{"erro": "<codigo>"}`:

| HTTP | Código | Significado |
|---|---|---|
| 400 | `parametros_invalidos` / `url_invalida` | parâmetro fora da faixa; URL que não é anúncio do ML |
| 401 | `nao_autorizado` | token ausente ou errado (sai antes de qualquer 400) |
| 429 | `limite_excedido` | passou de `ML_MAX_LINKS_PER_HOUR` |
| 502 | `bloqueado` / `sem_botao_afiliado` | o ML não entregou produtos (ou a navegação falhou, ex.: `net::ERR_*`); anúncio sem botão de afiliado. Em `/ofertas`, página 2 ou 3 sem produtos encerra a busca e devolve o que já veio |
| 503 | `cdp_indisponivel` / `sessao_expirada` | Chrome fora do ar; conta deslogada |
| 504 | `tempo_esgotado` | página ou botão não carregou a tempo |

## 2. Instalação na VPS (Ubuntu 22.04/24.04)

Tudo como root (ou com `sudo`), depois do [DEPLOY.md](DEPLOY.md) (Docker e
agente já rodando).

### 2.1 Pacotes e usuário

```bash
apt update
apt install -y xvfb x11vnc python3-venv git
# Google Chrome pelo .deb oficial (o pacote "chromium" do Ubuntu é snap e não serve aqui)
wget -O /tmp/chrome.deb https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
apt install -y /tmp/chrome.deb && rm /tmp/chrome.deb

# Usuário sem login, dono do Chrome e do serviço
useradd --system --create-home --home-dir /opt/ml-afiliado --shell /usr/sbin/nologin mlbot
```

### 2.2 Código e venv

```bash
sudo -u mlbot -s /bin/bash   # shell como mlbot só para instalar
git clone https://github.com/SEU_USUARIO/SEU_REPO.git /opt/ml-afiliado/app
python3 -m venv /opt/ml-afiliado/venv
/opt/ml-afiliado/venv/bin/pip install --require-hashes -r /opt/ml-afiliado/app/ml_service/requirements.lock
exit
```

O Playwright só se conecta ao Chrome já aberto (CDP): **não** rode
`playwright install`.

### 2.3 `/etc/ml-service.env`

```bash
TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
cat > /etc/ml-service.env <<EOF
ML_SERVICE_TOKEN=$TOKEN
CDP_URL=http://127.0.0.1:9222
ML_MIN_INTERVAL_SECONDS=3
ML_MAX_LINKS_PER_HOUR=30
ML_PAGE_TIMEOUT_MS=25000
EOF
chown root:mlbot /etc/ml-service.env
chmod 640 /etc/ml-service.env
unset TOKEN
```

O token precisa de pelo menos 32 caracteres (o serviço não sobe sem ele) e
nunca é logado. Copie o **mesmo** valor para `ML_SERVICE_TOKEN` no `.env` do
agente (seção 4).

### 2.4 Units

```bash
cp /opt/ml-afiliado/app/ml_service/deploy/{xvfb,chrome-cdp,ml-service}.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now xvfb chrome-cdp ml-service
systemctl status xvfb chrome-cdp ml-service --no-pager
```

- `chrome-cdp` reinicia sozinho uma vez por dia (`RuntimeMaxSec=1d`) e tem
  teto de memória (`MemoryMax=1500M`); a sessão fica no perfil, não se perde.
- `ml-service` sobe depois do Docker porque escuta no IP da ponte `docker0`.
- Logs: `journalctl -u ml-service -f` (e `-u chrome-cdp`).

### 2.5 Firewall

Os containers chegam no host pela ponte do Docker, que passa pelo `ufw`.
Libere só a porta do serviço, só para as redes do Docker:

```bash
ufw allow from 172.16.0.0/12 to 172.17.0.1 port 8100 proto tcp
```

Não libere 8100 nem 9222 para fora.

## 3. Login no Mercado Livre (VNC por túnel SSH)

O Chrome roda numa tela virtual. Para entrar na conta, você vê essa tela por
VNC, **sempre dentro de um túnel SSH**:

1. Na VPS, abra o VNC só para localhost, sem senha (o túnel é a proteção) e
   para uma única conexão:

   ```bash
   sudo -u mlbot x11vnc -display :99 -localhost -once -nopw
   ```

2. No seu computador, abra o túnel e deixe-o aberto:

   ```bash
   ssh -L 5900:localhost:5900 deploy@IP_DA_VPS
   ```

3. Conecte um cliente VNC (TigerVNC, RealVNC...) em `localhost:5900`.
4. No Chrome, entre em `https://www.mercadolivre.com.br` com a conta de
   afiliado (inclusive a verificação em duas etapas) e confira se a Barra de
   Afiliados aparece num anúncio.
5. Feche o cliente VNC: o `x11vnc` termina sozinho (`-once`).

Nunca abra a porta 5900 no firewall nem rode o `x11vnc` sem `-localhost`.

## 4. Ligar no agente

No `.env` do agente:

```dotenv
COMPOSE_FILE=docker-compose.yml:docker-compose.ml.yml
ML_SERVICE_TOKEN=<o mesmo de /etc/ml-service.env>
DISCOVERY_SOURCES=shopee,mercadolivre
# opcionais
ML_LINK_CACHE_HOURS=24
ML_ERROR_ALERT_THRESHOLD=3
ML_MIN_SCORE=70
```

`COMPOSE_FILE` faz o `docker compose` juntar o override
`docker-compose.ml.yml`, que dá ao agente `ML_SERVICE_URL` e o nome
`host.docker.internal`. Depois:

```bash
docker compose up -d
docker compose run --rm agent python main.py --dry-run
```

O que muda no agente:

- `DISCOVERY_SOURCES=shopee,mercadolivre`: cada ciclo busca numa fonte, em
  rodízio. Só `shopee` (o padrão) deixa o ML fora da descoberta: as ofertas
  do ML voltam a vir só do `/ml`.
- `mercadolivre` em `DISCOVERY_SOURCES` sem `ML_SERVICE_URL`/token válido: o
  agente **não sobe** (`ConfigError`).
- Ofertas do ML seguem o mesmo fluxo da Shopee (score, histórico próprio,
  cooldown, aprovação). O "preço anterior" do ML fica como `was` e **nunca**
  vira "de" na legenda.
- O score do ML redistribui o peso da comissão (o ML não informa comissão).
- `ML_MIN_SCORE` (0-100, opcional) é o score mínimo só das ofertas do ML;
  sem ele, vale o `MIN_SCORE` de todas as fontes. A Shopee não é afetada, e
  ofertas do `/ml` continuam dispensadas do score.
- Link: oferta do `/ml` usa o link do admin, sem chamar o serviço; as outras
  usam o cache por item (`ML_LINK_CACHE_HOURS`) ou `POST /link`. O link
  recebido é validado de novo.

## 5. Testes com curl

Na VPS (o token não vai para o histórico do shell):

```bash
TOKEN=$(sudo sed -n 's/^ML_SERVICE_TOKEN=//p' /etc/ml-service.env)
curl -s -H "Authorization: Bearer $TOKEN" http://172.17.0.1:8100/health
# {"cdp":true,"logado":true}
curl -s -H "Authorization: Bearer $TOKEN" "http://172.17.0.1:8100/ofertas?termo=fone%20bluetooth&limite=3"
curl -s -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"url":"https://www.mercadolivre.com.br/<anuncio>/p/MLB...."}' http://172.17.0.1:8100/link
curl -s http://172.17.0.1:8100/health
# {"erro":"nao_autorizado"}
unset TOKEN
```

`/link` gasta um link do limite horário. De dentro do container do agente:

```bash
docker compose exec agent python -c "import httpx, os; print(httpx.get(os.environ['ML_SERVICE_URL'] + '/health', headers={'Authorization': 'Bearer ' + os.environ['ML_SERVICE_TOKEN']}).text)"
```

## 6. Quando aparecer `sessao_expirada`

O ML desloga a conta de tempos em tempos. Sinais:

- alerta de saúde (dashboard, `get_stats`, `scripts/health_check.py`):
  "Mercado Livre: sessão do Chrome do ml_service expirou..." — sai **no
  primeiro erro**, sem esperar `ML_ERROR_ALERT_THRESHOLD`;
- `/health` responde `"logado": false`;
- posts do ML terminam em `link_refused`.

A busca de ofertas continua funcionando deslogada; só o link para. Para
resolver, faça o login de novo pela seção 3. O alerta some quando o próximo
link for gerado pelo serviço (link reaproveitado do cache não conta). Não é preciso reiniciar nada.

Outros erros:

| Erro | O que fazer |
|---|---|
| `cdp_indisponivel` | `systemctl status chrome-cdp xvfb`; `systemctl restart chrome-cdp` |
| `bloqueado` | o ML devolveu página sem produtos (captcha?): abra o VNC e veja a tela; aumente `ML_MIN_INTERVAL_SECONDS` |
| `sem_botao_afiliado` | anúncio sem a Barra de Afiliados (produto fora do programa); nada a fazer |
| `limite_excedido` | o limite de `ML_MAX_LINKS_PER_HOUR` foi atingido; espere ou ajuste |
| `servico_inacessivel` (no agente) | `systemctl status ml-service`, regra do `ufw`, `COMPOSE_FILE` no `.env` |
| `nao_autorizado` (no agente) | `ML_SERVICE_TOKEN` do `.env` diferente do de `/etc/ml-service.env` |

## 7. Atualizar

```bash
sudo -u mlbot git -C /opt/ml-afiliado/app pull
sudo -u mlbot /opt/ml-afiliado/venv/bin/pip install --require-hashes -r /opt/ml-afiliado/app/ml_service/requirements.lock
systemctl restart ml-service
```

O perfil do Chrome (`/opt/ml-afiliado/chrome-perfil`) guarda a sessão da sua
conta: não copie, não versione e não faça backup dele em lugar compartilhado.
