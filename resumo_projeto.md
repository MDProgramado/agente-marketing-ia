# Resumo do Projeto: `agente_google_trends`

## Visão Geral

Agente Python assíncrono que descobre produtos da Shopee pela API oficial de afiliados, calcula um score determinístico com dados reais, gera link curto de afiliado e publica foto + legenda em canais do Telegram por nicho. Alvo futuro: Mercado Livre e WhatsApp.

## Fluxo

```mermaid
graph TD
    A["Loop principal (a cada CYCLE_INTERVAL_HOURS)"] --> B["Sorteia nicho (config/niches.py)"]
    B --> C["ShopeeService.search_products: productOfferV2"]
    C --> D["scoring.calculate_score: vendas, nota, desconto, comissão"]
    D --> E{"score >= MIN_SCORE e tem imagem?"}
    E -->|Não| X["Pula"]
    E -->|Sim| F["is_real_promotion: mediana de price_history"]
    F --> G["ShopeeService.generate_short_link (productLink)"]
    G -->|recusado| X
    G --> H["CaptionService: LLM gera só a frase de copy"]
    H --> I["build_post_caption: preço/desconto/link em código"]
    I --> J["scheduled_posts (pending, com nicho/canal/sub_ids/preço)"]
    J --> K["SchedulerService: limites por canal, claim pending→sending"]
    K --> L["TelegramService.send_photo no canal do nicho"]
    M["MetricsJob (a cada 6h)"] --> N["conversionReport → affiliate_conversion → product_performance"]
```

## Estrutura

| Caminho | Função |
|---------|--------|
| `main.py` | Entrypoint (`--dry-run` simula um ciclo sem gravar nem enviar) |
| `core/agent.py` | `MarketingAgent`: descoberta, score, promoção, link, copy, agendamento |
| `core/scheduler.py` | `SchedulerService`: publica no máximo uma vez, com limite diário, intervalo e janela por canal |
| `core/metrics.py` | `MetricsJob`: atribui pedidos/comissão a cada post pelo sub_id `p<id>` |
| `services/shopee.py` | Cliente GraphQL próprio da Shopee Affiliate Open API (assinatura SHA256, retry no erro 10030) |
| `services/scoring.py` | Score determinístico e regra de queda real de preço |
| `services/caption.py` | Copy via LLM (sanitizada) e montagem determinística da legenda |
| `services/telegram.py` | `sendPhoto`/`sendMessage` com retry que não duplica posts |
| `models/db.py` | Tabelas SQLModel |
| `models/migrations.py` | Migrações versionadas (`schema_version`) |
| `models/schemas.py` | `ProductOpportunity` |
| `config/settings.py` | Configuração via `.env` (`pydantic-settings`) e engine do banco |
| `config/niches.py` | `NICHES`: nicho → keywords; o canal de cada nicho vem de `TELEGRAM_CHANNELS` |
| `docker-compose.yml` | Serviços `agent` e `dashboard`, volume do banco, healthchecks |
| `docs/DEPLOY.md` | Deploy em VPS Linux com proxy reverso HTTPS |
| `dashboard/app.py` | Dashboard FastAPI com HTTP Basic: métricas por nicho e canal |
| `scripts/smoke_shopee.py` | Smoke test com credenciais reais (`--introspect` mostra o schema) |
| `scripts/debug_telegram.py` | Diagnóstico do bot do Telegram |
| `tests/` | Testes pytest (APIs mockadas com `httpx.MockTransport`) |
| `models/offer.py` | `Offer` normalizado (multi-marketplace: preço de referência tipado, cupom, relâmpago) |
| `services/marketplaces/` | Interface `MarketplaceAdapter` e `ShopeeAdapter` |
| `services/coupons.py` | Cupons do banco (única fonte de código de cupom) |
| `services/sinks/` | Entrega: `TelegramSink`, `WhatsAppQueueSink` (lotes para o admin), `WhatsAppUnofficialSink` |
| `services/whatsapp_format.py` | Oferta em texto de WhatsApp (sem HTML) |
| `core/admin_bot.py` | Comandos do admin no Telegram (`/feito`, `/lotes`, `/wa_off`...) |
| `core/operator.py`, `mcp_server/` | As 6 operações do operador e o servidor MCP (stdio) |
| `core/health.py`, `scripts/health_check.py` | Problemas de saúde (imprime só quando há problema) |
| `whatsapp_sender/` | Serviço Node isolado (Baileys) para envio não oficial, desligado por padrão |
| `hermes/` | Imagem e config de exemplo do Hermes como operador |
| `docs/WHATSAPP.md`, `docs/HERMES.md` | Guias da fila do WhatsApp e do Hermes |

## Regras

Ver `AGENTS.md`: link de afiliado sempre pela API oficial, nada de URL crua nem parâmetros de tracking de terceiros, e o LLM nunca decide preço, desconto ou link.

## Status dos posts

`draft` → `pending` → `sending` → `published` | `failed` (não saiu) | `unknown` (pode ter saído; nunca reenviado automaticamente). Também `link_refused`, `expired`, `cancelled`.

## Desenvolvimento

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
python -c "import main"
python main.py --dry-run
```
