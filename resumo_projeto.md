# Resumo do Projeto: `agente_google_trends`

## Visão Geral

Agente Python assíncrono que descobre produtos da Shopee em tendência, gera links de afiliado pela API oficial e publica vídeos com legenda em canais do Telegram organizados por nicho. Alvo futuro: Mercado Livre e WhatsApp.

## Arquitetura

```mermaid
graph TD
    A["Loop principal (a cada 6h)"] --> B["Sorteia nicho (config/niches.py)"]
    B --> C["SearchService — Serper API"]
    C --> D["AnalysisService — LLM via OpenRouter"]
    D --> E{"Score ≥ min_virality_score?"}
    E -->|Sim| F["VideoService — yt-dlp"]
    E -->|Não| G["Pula produto"]
    F --> H["VideoEditorService (opcional)"]
    H --> I["CaptionService — LLM"]
    I --> J["ShopeeService — API de afiliados"]
    J --> K["SchedulerService — post agendado"]
    K --> L["TelegramService — envio"]
    L --> M["models/db.py — persistência"]
```

## Estrutura de Arquivos

| Arquivo | Função |
|---------|--------|
| `main.py` | Entrypoint: inicializa o agente e roda `MarketingAgent.start()` |
| `core/agent.py` | Orquestrador `MarketingAgent`: ciclo principal, memória de produtos, agendamento e resolução de link |
| `core/scheduler.py` | `SchedulerService`: publica posts pendentes e lê arquivos de legenda |
| `services/search.py` | `SearchService`: tendências, vídeos e URL do produto via Serper |
| `services/analysis.py` | `AnalysisService`: análise de mercado com resposta estruturada (`instructor`) |
| `services/video.py` | `VideoService`: priorização, filtro e download de vídeos com `yt-dlp` |
| `services/video_editor.py` | `VideoEditorService`: edição opcional (Whisper + LLM + FFmpeg) |
| `services/caption.py` | `CaptionService`: geração de legendas e fallback |
| `services/telegram.py` | `TelegramService`: envio de vídeo e mensagens |
| `services/shopee.py` | `ShopeeService`: geração de link de afiliado pela API oficial |
| `models/db.py` | Modelos SQLModel: `SentProduct`, `ProductPerformance`, `ScheduledPost` |
| `models/schemas.py` | Schemas Pydantic usados pelo LLM e pelos serviços |
| `models/__init__.py` | Re-exports do pacote `models` |
| `config/settings.py` | Configuração centralizada carregada do `.env` |
| `config/niches.py` | Lista de nichos sorteados a cada ciclo |
| `dashboard/app.py` | API FastAPI do dashboard: `/`, `/health`, `/api/products` |
| `debug_telegram.py` | Script de diagnóstico do bot do Telegram |
| `test_setup.py` | Verificação manual de imports e integração dos serviços |
| `requirements.txt` | Dependências do projeto |
| `.env.example` | Modelo das variáveis de ambiente (sem valores reais) |
| `Dockerfile` | Container Python 3.12-slim com FFmpeg |
| `AGENTS.md` | Regras de segurança, afiliados, verificação e commits |

## Stack Tecnológica

| Categoria | Tecnologia |
|-----------|-----------|
| **Linguagem** | Python async (3.12 no Docker) |
| **LLM** | GPT-4o-mini via OpenRouter (configurável em `LLM_MODEL`) |
| **Respostas estruturadas** | `instructor` + Pydantic |
| **Busca web** | Serper API |
| **Download de vídeo** | `yt-dlp` + FFmpeg |
| **Edição de vídeo (desativada)** | Whisper (lazy) + LLM + FFmpeg via `subprocess` |
| **Banco de dados** | SQLite + aiosqlite (async) |
| **ORM** | SQLModel / SQLAlchemy |
| **Afiliados** | Shopee Affiliate API |
| **Notificações** | Telegram Bot API |
| **Dashboard** | FastAPI + Jinja2 |
| **Deploy** | Docker |

## Componentes Principais

### 1. Coleta de tendências (`services/search.py`)
Busca no Google via Serper com filtro `site:shopee.com.br`, em português e localizado para o Brasil.

### 2. Análise de mercado (`services/analysis.py`)
Envia os resultados ao LLM com `instructor` e classifica cada oportunidade com `virality_score`; só produtos acima de `MIN_VIRALITY_SCORE` seguem no fluxo.

### 3. Busca e download de vídeos (`services/video.py`)
Busca vídeos via Serper, prioriza YouTube e Shopee, filtra conteúdos genéricos e baixa com `yt-dlp` (máximo 720p).

### 4. Edição de vídeo (`services/video_editor.py`)
Pipeline v2: transcrição com Whisper, identificação de momentos virais pelo LLM e corte/concatenação com FFmpeg. Desativada por padrão (`ENABLE_VIDEO_EDITING=false`); Whisper é carregado sob demanda.

### 5. Geração de legendas (`services/caption.py`)
Legenda em português com emojis, CTA e hashtags, com template de fallback.

### 6. Link de afiliado (`services/shopee.py`)
Geração do link pela API oficial da Shopee. O agente funciona sem `shopee_affiliate` instalado, mas nesse caso não gera links de afiliado.

### 7. Agendamento e publicação (`core/scheduler.py`)
Posts são salvos em `ScheduledPost` com delay padrão de 2 horas; o scheduler publica pendências em background.

### 8. Orquestração (`core/agent.py`)
`MarketingAgent` monta os clientes compartilhados, instancia os serviços, controla concorrência de buscas e executa o ciclo completo.

## Modelos de Dados

```mermaid
erDiagram
    SentProduct {
        int id PK
        string product_name
        int virality_score
        datetime sent_at
    }
    ProductPerformance {
        int id PK
        string product_name
        string source_url
        datetime posted_at
        int views
        int clicks
        int orders
        float commission_earned
        int items_sold
        datetime last_updated
    }
    ScheduledPost {
        int id PK
        string product_name
        string video_path
        string caption_file
        string affiliate_link
        datetime scheduled_time
        string status
        string social_media
        datetime created_at
        datetime posted_at
    }
```

## Configuração

As variáveis estão listadas em `.env.example` e carregadas por `config/settings.py` via `pydantic-settings`. Nunca committar `.env`. O FFmpeg é detectado automaticamente no PATH ou via `imageio-ffmpeg`; `FFMPEG_PATH` permite informar um caminho explícito.

## Dashboard

- `/`: página HTML com métricas e tabelas de produtos e posts agendados.
- `/health`: health check usado pelo Dockerfile.
- `/api/products`: API JSON com produtos e desempenho.

## Pontos de Atenção

- Nunca publicar URL crua de produto nem URL com parâmetros de tracking de terceiros; links de afiliado devem vir da API oficial (`AGENTS.md`).
- `_resolve_affiliate_link` em `core/agent.py` ainda pode retornar a URL de origem quando a API de afiliados não está disponível — revisar antes de publicar.
- `openai-whisper` é opcional e só é necessário quando `ENABLE_VIDEO_EDITING=true`.
- Os campos de métricas de `ProductPerformance` são registrados, mas não recebem atualização automática.

## Fluxo de Execução

1. Inicializa banco, FFmpeg e scheduler em background.
2. Sorteia um nicho de `config/niches.py`.
3. Busca tendências com `SearchService`.
4. Analisa resultados com `AnalysisService`.
5. Para cada produto acima do limite de viralidade e ainda não enviado:
   - baixa vídeo de review/unboxing;
   - gera legenda com `CaptionService`;
   - obtém link de afiliado com `ShopeeService`;
   - agenda o post e envia ao Telegram;
   - registra produto e desempenho no banco.
6. Aguarda `CYCLE_INTERVAL_HOURS` e repete o ciclo.
