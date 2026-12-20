# Resumo do Projeto: `agente_google_trends`

## Visão geral

Agente Python assíncrono de afiliados que:

- descobre produtos da Shopee pela API oficial de afiliados (GraphQL assinado
  com SHA256);
- recebe ofertas do Mercado Livre por entrada manual no bot (`/ml`), porque o
  ML não tem API de afiliado, e, opcionalmente, busca ofertas e gera links do
  ML pelo `ml_service` (serviço isolado com Chrome logado via CDP), em rodízio
  com a Shopee (`DISCOVERY_SOURCES`);
- cria posts com os cupons do canal oficial de afiliados do ML: o
  `coupon_reader` (container próprio, conta secundária do Telegram) grava as
  mensagens num volume, o agente lê os cupons e posta os produtos elegíveis
  com o preço com cupom **estimado** (`~`), por padrão com aprovação
  (`COUPONS_ENABLED`, ver `docs/CUPONS.md`);
- decide o que postar com regras determinísticas: score, histórico de preço
  próprio, cooldown e filtro de quase duplicados. O LLM só escreve uma frase
  de copy;
- publica foto + legenda nos canais do Telegram de cada um dos 7 grupos de
  destino (uma oferta pode ir a mais de um; `docs/GRUPOS.md`) e leva as ofertas ao
  WhatsApp: fila assistida (lotes para o admin colar no Canal) ou, com
  `WHATSAPP_MODE=waha`, mensagens nos grupos por nicho pelo WAHA (não oficial,
  ver `docs/WHATSAPP.md`);
- mede pedidos e comissão por post (`conversionReport`) e mostra tudo num
  dashboard;
- pode ser operado pelo Hermes Agent via MCP (8 ferramentas auditadas, inclusive
  busca e publicação sob demanda, executadas pelo agente: `core/on_demand.py`).

## Fluxo

```mermaid
graph TD
    A["Ciclo (a cada CYCLE_INTERVAL_HOURS)"] --> B["Rodízio: categoria e busca há mais tempo sem uso (core/rotation.py)"]
    B --> B2{"DISCOVERY_SOURCES (rodízio)"}
    B2 -->|shopee| C["ShopeeAdapter.search_offers"]
    B2 -->|mercadolivre| C3["MercadoLivreAdapter → ml_service GET /ofertas"]
    C3 --> R
    M0["/ml do admin"] --> C2["ManualMarketplaceAdapter (link validado)"]
    W0["Watchlist 03:00"] --> W1["get_offers_by_ids (item a item)"]
    C --> R["record_observations: 1 preço por item por dia"]
    C2 --> R
    W1 --> R
    R --> D["score + quase duplicados + cooldown"]
    D --> E["evaluate: queda real? (mediana sem 3 dias, ≥10%, abaixo do p25)"]
    E --> F["link de afiliado (API oficial / link do admin no ML / ml_service POST /link)"]
    F --> G["LLM: só a frase de copy"]
    G --> H["legenda montada em código"]
    H --> I{"REQUIRE_APPROVAL?"}
    I -->|sim| J["awaiting_approval (+ item do WhatsApp em wa_held)"]
    I -->|não| K["pending (+ item do WhatsApp: wa_queued na fila, pending no grupo)"]
    J -->|approve_post| K
    K --> L["SchedulerService: cota, intervalo, janela, pausa → Telegram"]
    L --> S["published → sent_product (cooldown)"]
    K -->|"WHATSAPP_MODE=fila"| Q["WhatsAppQueueSink: lotes por nicho nas horas do digest → admin"]
    K -->|"WHATSAPP_MODE=waha"| Q2["WahaGroupSink (laço próprio): 1 por rodada, limites e aquecimento → WAHA → grupo do nicho"]
    MJ["MetricsJob (6 h)"] --> MP["conversionReport → product_performance por post"]
    T0["Canal oficial de cupons do ML"] --> T1["coupon_reader → inbox/msg_id.json"]
    T1 --> T2["CouponIngestJob: parse → ml_coupon"]
    T2 --> T3["CouponJob: ml_service GET /lista → compra mínima → cupom na oferta"]
    T3 --> D
```

## Estrutura

| Caminho | Função |
|---------|--------|
| `main.py` | Entrypoint (`--dry-run` simula um ciclo sem gravar nem enviar) |
| `core/agent.py` | `MarketingAgent`: ciclo, relâmpago, `/ml`, cooldown, agendamento |
| `core/scheduler.py` | Publica no máximo uma vez por post; cota, intervalo, janela, pausa e expiração |
| `core/window.py` | Janela de postagem e dia local (funções puras, também usadas pelo MCP do Hermes) |
| `core/sent.py` | Registro de envio (`sent_product`), gravado só quando o post sai |
| `core/watchlist.py` | Consulta diária de preços por id, em rodízio |
| `core/metrics.py` | Atribui pedidos/comissão a cada post pelo sub_id `p<id>` |
| `core/admin_bot.py` | Comandos do admin no Telegram (`/ml`, `/feito`, `/lotes`, `/cupons`, `/wa_off`...) |
| `core/wa_state.py` | Kill switch, erros, status da sessão e limites do envio aos grupos do WhatsApp (no banco) |
| `core/operator.py`, `mcp_server/` | As 8 operações do operador e o servidor MCP (stdio) |
| `core/stock.py` | Estoque por grupo: o ciclo busca em lote e guarda candidatas; um laço próprio publica aos poucos para bater a meta de cada grupo |
| `core/on_demand.py` | Executa no agente as buscas e publicações sob demanda pedidas pelo MCP (pedido e resultado no banco) |
| `core/health.py`, `scripts/health_check.py` | Problemas de saúde (imprime só quando há problema) |
| `services/shopee.py` | Cliente GraphQL da Shopee (assinatura, retry em 10030/429/5xx/rede) |
| `services/marketplaces/` | `MarketplaceAdapter`, `ShopeeAdapter`, o adapter manual do ML e o `MercadoLivreAdapter` (cliente HTTP do `ml_service`) |
| `ml_service/` | Serviço isolado do ML (fora do Docker): FastAPI + Playwright via CDP no Chrome logado; parser, URLs, navegador, units systemd em `deploy/` (ver `docs/ML_SERVICE.md`) |
| `coupon_reader/` | Leitor do canal de cupons do ML (Telethon, container próprio, perfil `coupons`): só lê o canal e grava `inbox/<msg_id>.json`; sem banco nem token do bot (ver `docs/CUPONS.md`) |
| `core/coupon_ingest.py`, `core/coupon_job.py` | Inbox → tabela `ml_coupon` (parse em `services/ml_coupons.py`) e posts com cupom pelos produtos da lista do `bit.ly` |
| `docker-compose.ml.yml` | Override que dá ao agente o `ML_SERVICE_URL` (`COMPOSE_FILE`) |
| `services/price_history.py` | Histórico de preço e a regra de queda real |
| `services/dedup.py` | Quase duplicados pelo título (ver `docs/DEDUP.md`) |
| `services/caption.py`, `services/whatsapp_format.py` | Copy via LLM (sanitizada) e legendas montadas em código |
| `services/coupons.py` | Cupons cadastrados pelo admin (`/cupons`) |
| `services/ml_coupons.py` | Parser dos posts do canal oficial de cupons do ML e preço estimado com cupom |
| `services/sinks/` | Entrega: Telegram, fila assistida do WhatsApp, grupos do WhatsApp (`waha_group.py`) |
| `services/waha.py` | Cliente HTTP do WAHA (container `waha` do compose, motor GOWS, perfil `waha`); nunca repete um envio |
| `services/telegram.py` | `sendPhoto`/`sendMessage` com retry que não duplica posts |
| `models/` | Tabelas SQLModel, `Offer` e migrações versionadas (`schema_version`) |
| `config/` | Configuração via `.env` (validada ao iniciar) e mapeamento de categorias, dos 7 grupos de destino e das buscas próprias de cada grupo (`routing.py`) |
| `dashboard/app.py` | Dashboard FastAPI com HTTP Basic |
| `hermes/` | Imagem e config de exemplo do Hermes como operador |
| `scripts/` | Smoke test da Shopee, simulação do histórico, diagnóstico do Telegram, grupos do WhatsApp, início no Render |
| `docs/` | Deploy (VPS e Render), WhatsApp, Hermes, Mercado Livre (manual e `ml_service`), cupons do ML, quase duplicados |
| `tests/` | pytest (APIs mockadas com `httpx.MockTransport`; nenhum teste usa rede) |

## Regras

Ver `AGENTS.md`:

- link de afiliado pela API oficial (exceção documentada: o link do ML vem da
  Barra de Afiliados, pelo admin ou pelo `ml_service`, e é sempre validado);
- nada de URL crua nem parâmetros de rastreio de terceiros;
- o LLM nunca decide preço, desconto, cupom ou link;
- "de/por" só com queda real no histórico próprio;
- preço com cupom é sempre estimativa, com `~`, e só de cupons do canal
  oficial do ML;
- a sessão do WhatsApp fica só no container do WAHA; um post nunca é reenviado;
- o agente nunca guarda a sessão do Telegram; o `coupon_reader` nunca acessa o
  banco nem o token do bot.

## Status dos posts

- Telegram: `draft` → (`awaiting_approval` →) `pending` → `sending` →
  `published` | `failed` (não saiu) | `unknown` (pode ter saído; nunca
  reenviado automaticamente). Também `link_refused`, `expired`, `rejected`,
  `cancelled`.
- WhatsApp, fila assistida: `draft` → (`wa_held` →) `wa_queued` → `wa_batched`;
  também `expired` e `rejected`.
- WhatsApp, grupos: `draft` → (`wa_held` →) `pending` → `sending` → `published`
  | `failed` | `unknown`, como no Telegram.

## Desenvolvimento

```bash
pip install -r requirements.lock -r requirements-dev.txt
pytest
ruff check .
python -c "import main"
python main.py --dry-run
python scripts/simulate_price_history.py   # 10 dias simulados da regra de preço

# ml_service (venv próprio, Python 3.10+)
pip install --require-hashes -r ml_service/requirements.lock
pip install -r requirements-dev.txt
pytest ml_service/tests

# coupon_reader (Python 3.12; testes com cliente do Telegram falso)
pip install --require-hashes -r coupon_reader/requirements.lock
pytest coupon_reader/tests
```
