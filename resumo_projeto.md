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
    I --> J["scheduled_posts (pending)"]
    J --> K["SchedulerService → TelegramService.send_photo"]
```

## Estrutura

| Caminho | Função |
|---------|--------|
| `main.py` | Entrypoint (`--dry-run` simula um ciclo sem gravar nem enviar) |
| `core/agent.py` | `MarketingAgent`: descoberta, score, promoção, link, copy, agendamento |
| `core/scheduler.py` | `SchedulerService`: publica posts pendentes no Telegram |
| `services/shopee.py` | Cliente GraphQL próprio da Shopee Affiliate Open API (assinatura SHA256, retry no erro 10030) |
| `services/scoring.py` | Score determinístico e regra de queda real de preço |
| `services/caption.py` | Copy via LLM (sanitizada) e montagem determinística da legenda |
| `services/telegram.py` | `sendPhoto`/`sendMessage` com retry que não duplica posts |
| `models/db.py` | Tabelas SQLModel |
| `models/migrations.py` | Migrações versionadas (`schema_version`) |
| `models/schemas.py` | `ProductOpportunity` |
| `config/settings.py` | Configuração via `.env` (`pydantic-settings`) e engine do banco |
| `config/niches.py` | Keywords de busca por nicho |
| `dashboard/app.py` | Dashboard FastAPI |
| `scripts/smoke_shopee.py` | Smoke test com credenciais reais (`--introspect` mostra o schema) |
| `scripts/debug_telegram.py` | Diagnóstico do bot do Telegram |
| `tests/` | Testes pytest (APIs mockadas com `httpx.MockTransport`) |

## Regras

Ver `AGENTS.md`: link de afiliado sempre pela API oficial, nada de URL crua nem parâmetros de tracking de terceiros, e o LLM nunca decide preço, desconto ou link.

## Desenvolvimento

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
python -c "import main"
python main.py --dry-run
```
