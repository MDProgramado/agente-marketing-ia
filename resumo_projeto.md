# 📊 Resumo do Projeto: `agente_google_trends`

## Visão Geral

Este é um **agente autônomo de marketing de afiliados** focado na **Shopee**. Ele opera em loop contínuo (a cada 6 horas), descobrindo produtos virais em tendência, baixando vídeos de review/unboxing, gerando legendas com IA e enviando tudo via Telegram — tudo automatizado.

---

## 🏗️ Arquitetura

```mermaid
graph TD
    A["🔄 Loop Principal<br/>(a cada 6h)"] --> B["🎲 Sorteia Nicho<br/>(40 nichos cadastrados)"]
    B --> C["🔍 Serper API<br/>Busca no Google"]
    C --> D["🧠 LLM (GPT-4o-mini)<br/>Análise de mercado"]
    D --> E{"Score ≥ 75?"}
    E -->|Sim| F["🎥 Busca Vídeos<br/>(YouTube > Shopee > Outros)"]
    E -->|Não| G["⏭️ Pula produto"]
    F --> H["⬇️ Download via yt-dlp"]
    H --> I["✍️ Gera Legenda via LLM"]
    I --> J["🔗 Busca URL Shopee<br/>+ Link Afiliado"]
    J --> K["📅 Agenda Post<br/>(+2h delay)"]
    K --> L["📤 Envia para Telegram"]
    L --> M["💾 Salva no banco"]
```

---

## 📁 Estrutura de Arquivos

| Arquivo | Função |
|---------|--------|
| [main.py](file:///c:/Users/11/OneDrive/Documentos/REPOSITORIOS/PROJETOS%20PESSOAIS/AUTOMAÇÃO/agente_google_trends/main.py) | **Core do agente** — toda a lógica de coleta, análise, download, geração de legenda e envio |
| [models.py](file:///c:/Users/11/OneDrive/Documentos/REPOSITORIOS/PROJETOS%20PESSOAIS/AUTOMAÇÃO/agente_google_trends/models.py) | Modelos de banco de dados (SQLModel): `SentProduct`, `ProductPerformance`, `ScheduledPost` |
| [dashboard.py](file:///c:/Users/11/OneDrive/Documentos/REPOSITORIOS/PROJETOS%20PESSOAIS/AUTOMAÇÃO/agente_google_trends/dashboard.py) | Dashboard web (FastAPI + Jinja2) para visualizar produtos e métricas |
| [debug_telegram.py](file:///c:/Users/11/OneDrive/Documentos/REPOSITORIOS/PROJETOS%20PESSOAIS/AUTOMAÇÃO/agente_google_trends/debug_telegram.py) | Script de diagnóstico para validar bot do Telegram |
| [Dockerfile](file:///c:/Users/11/OneDrive/Documentos/REPOSITORIOS/PROJETOS%20PESSOAIS/AUTOMAÇÃO/agente_google_trends/Dockerfile) | Container Docker (Python 3.12-slim + FFmpeg) |
| `requirements.txt` | Dependências do projeto |
| `.env` | Variáveis de ambiente (chaves de API) |

---

## 🔧 Stack Tecnológica

| Categoria | Tecnologia |
|-----------|-----------|
| **Linguagem** | Python 3.12 (async) |
| **LLM** | GPT-4o-mini via OpenRouter |
| **Respostas Estruturadas** | `instructor` (Pydantic + LLM) |
| **Busca Web** | Serper API (Google Search) |
| **Download de Vídeo** | `yt-dlp` + FFmpeg |
| **Edição de Vídeo (desativado)** | `moviepy` + `whisper` + LangChain (RAG) |
| **Banco de Dados** | SQLite + aiosqlite (async) |
| **ORM** | SQLModel / SQLAlchemy |
| **Afiliados** | Shopee Affiliate API |
| **Notificações** | Telegram Bot API |
| **Dashboard** | FastAPI + Jinja2 |
| **Deploy** | Docker (preparado para Railway) |

---

## 🧩 Componentes Principais

### 1. Coleta de Tendências (`search_trends`)
- Usa a **Serper API** para buscar no Google com filtro `site:shopee.com.br`
- Busca em português, localizado para o Brasil
- Retry automático (3 tentativas com backoff exponencial)

### 2. Análise de Mercado (`analyze_market`)
- Envia os snippets dos resultados para o **GPT-4o-mini**
- Usa `instructor` para obter resposta estruturada (`MarketAnalysisResult`)
- Classifica o mercado em: `Alta Demanda`, `Saturado`, `Emergente` ou `Estável`
- Cada produto recebe um **virality_score** (0-100), só os ≥75 seguem

### 3. Busca e Download de Vídeos (`search_product_videos`)
- Busca vídeos via Serper Videos API com 4 variações de query
- **Prioridade**: YouTube > Shopee > Outros
- Filtra vídeos genéricos (guias, comparações, etc.)
- Download via `yt-dlp` (resolução máxima 720p, formato MP4)

### 4. Edição de Vídeo com IA (`edit_video_with_ai`) — ⚠️ **DESATIVADO**
> [!WARNING]
> Este módulo está **comentado no código** (`main.py` linhas 555-556). Ele depende de imports que estão no topo do arquivo mas não são usados ativamente.

- Transcreve áudio com **Whisper** (modelo `tiny`)
- Vetoriza segmentos com **HuggingFace embeddings** + **ChromaDB**
- Usa **MultiQueryRetriever** (LangChain) para encontrar trechos virais
- Edita com **MoviePy** concatenando os trechos relevantes

### 5. Geração de Legendas (`generate_caption`)
- Gera legendas em português com emojis, CTA e hashtags
- Tom configurável (padrão: "entusiasmado")
- Limite de 200 caracteres
- Fallback com template simples em caso de erro

### 6. Link de Afiliado (`find_shopee_product_url`)
- Busca URL do produto na Shopee via Google
- Gera link encurtado de afiliado via **Shopee Affiliate API**

### 7. Agendamento de Posts (`schedule_post` / `process_scheduled_posts`)
- Agenda posts com delay configurável (padrão: 2h)
- Scheduler roda em background a cada 10 minutos
- Status: `pending` → `published`

### 8. Notificação via Telegram (`send_alert`)
- Envia vídeo + legenda formatada em Markdown
- Inclui: nome do produto, score, gancho, hashtags e link de compra

---

## 🗄️ Modelos de Dados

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

---

## 🎯 Nichos Cobertos (40 categorias)

O agente rotaciona entre nichos de **alto potencial** para 2026:

| Área | Exemplos de Queries |
|------|-------------------|
| **Beleza** | skincare viral tiktok, makeup viral shopee, perfumes importados |
| **Moda** | roupas casuais femininas, tênis conforto, jaquetas jeans |
| **Casa** | decoração sala barata, organizadores cozinha, iluminação criativa |
| **Fitness** | academia caseira, suplementos, roupas fitness, balança inteligente |
| **Pet** | brinquedos cães, cama pet, acessórios gatos |
| **Tech** | fones bluetooth, smartwatch, carregador portátil, caixa de som |
| **Cozinha** | eletroportáteis, panelas, utensílios de bolo, processador |
| **Infantil** | brinquedos educativos, jogos tabuleiro, videogame retro |
| **Ferramentas** | ferramentas multiúso, kit jardinagem, furadeira |
| **Automotivo** | acessórios carro, câmera ré, purificador ar veicular |

---

## 📊 Dashboard

- **Rota `/`**: Página HTML com cards de métricas (produtos enviados, cliques, comissão) + tabelas de produtos recentes e posts agendados
- **Rota `/api/products`**: API JSON com lista de produtos e performance
- Usa FastAPI com engine **síncrona** (separada do agente assíncrono)

---

## ⚠️ Observações e Pontos de Atenção

> [!IMPORTANT]
> **Caminho hardcoded do FFmpeg** — O path `C:\Users\11\Downloads\ffmpeg-8.1-full_build\...` está hardcoded no `main.py` (linha 33). Isso vai quebrar em qualquer ambiente que não seja a sua máquina local. O Dockerfile já instala o FFmpeg corretamente, mas esse path fixo é um problema.

> [!WARNING]
> **Módulo de edição de vídeo desativado** — O sistema RAG com Whisper + LangChain + ChromaDB está implementado mas comentado. Os imports (`whisper`, `moviepy`, `langchain`, `HuggingFaceEmbeddings`, etc.) ainda são carregados, consumindo memória desnecessariamente.

> [!NOTE]
> **Dependências faltantes no `requirements.txt`** — Vários pacotes usados no código não estão listados:
> - `shopee_affiliate` (import customizado?)
> - `langchain-openai`, `langchain-community`, `langchain-text-splitters`
> - `chromadb`
> - `openai-whisper`
> - `sentence-transformers` (para HuggingFaceEmbeddings)
> - `fastapi`, `uvicorn`, `jinja2`

> [!NOTE]
> **Performance tracking incompleto** — Os campos `views`, `clicks`, `orders`, `commission_earned` e `items_sold` da tabela `ProductPerformance` são criados mas **nunca atualizados** pelo agente. Não há integração para puxar métricas reais.

---

## 🔄 Fluxo de Execução

1. **Inicializa** banco de dados e scheduler em background
2. **Sorteia** 1 nicho aleatório dos 40 disponíveis
3. **Busca** tendências no Google via Serper
4. **Analisa** resultados com GPT-4o-mini (resposta estruturada)
5. Para cada produto com score ≥ 75 (e que não foi enviado antes):
   - Busca e baixa vídeo de review/unboxing
   - Gera legenda criativa com IA
   - Busca/gera link de afiliado Shopee
   - Agenda post (+2h)
   - Envia alerta via Telegram
   - Salva no banco de dados
6. **Dorme 6 horas** e repete o ciclo
