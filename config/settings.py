"""Configuração centralizada do agente de marketing."""
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool


class Settings(BaseSettings):
    """Configurações do agente, carregadas do .env."""

    # APIs externas
    openrouter_api_key: str
    telegram_bot_token: str
    telegram_chat_id: str

    # Banco de dados
    database_url: str = "sqlite+aiosqlite:///marketing_agent.db"

    # Shopee (obrigatórias: ShopeeService falha ao iniciar sem elas)
    shopee_api_app_id: str = ""
    shopee_api_secret: str = ""

    # Timing do agente
    cycle_interval_hours: int = 6
    scheduler_interval_seconds: int = 600

    # Score determinístico (pesos devem somar 1.0)
    score_weight_sales: float = 0.40
    score_weight_rating: float = 0.30
    score_weight_discount: float = 0.20
    score_weight_commission: float = 0.10

    # Filtro de score mínimo para postar
    min_score: int = 75

    # Regra de promoção: preço atual deve estar X% abaixo da mediana dos últimos N dias
    price_drop_min_pct: int = 20
    price_history_days: int = 30

    # Métricas: job que consulta conversionReport da Shopee
    metrics_interval_hours: int = 6
    metrics_lookback_days: int = 30

    # Modelo LLM (usado apenas para copy/legenda)
    llm_model: str = "openai/gpt-4o-mini"

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()

# --- Engine do banco ---
_IS_SQLITE = settings.database_url.startswith("sqlite")


def _sqlite_pragmas(dbapi_conn, _record) -> None:
    """WAL permite agent e dashboard lerem/escreverem o mesmo arquivo ao mesmo tempo."""
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def sync_database_url(url: str) -> str:
    """URL síncrona equivalente (dashboard): remove o driver async."""
    return url.replace("+aiosqlite", "").replace("+asyncpg", "+psycopg")


def create_sync_engine(url: str | None = None) -> Engine:
    """Engine síncrona com as mesmas configurações da async (usada pelo dashboard)."""
    url = sync_database_url(url or settings.database_url)
    if url.startswith("sqlite"):
        eng = create_engine(url, echo=False, poolclass=NullPool)
        event.listen(eng, "connect", _sqlite_pragmas)
        return eng
    return create_engine(url, echo=False, pool_pre_ping=True)


# NullPool no SQLite: conexões baratas e sem amarrar o pool a um event loop.
if _IS_SQLITE:
    engine = create_async_engine(settings.database_url, echo=False, poolclass=NullPool)
    event.listen(engine.sync_engine, "connect", _sqlite_pragmas)
else:
    engine = create_async_engine(settings.database_url, echo=False, pool_pre_ping=True)
