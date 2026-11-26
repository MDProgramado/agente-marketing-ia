"""Configuração centralizada do agente de marketing."""
import os
import shutil
import sys
from loguru import logger
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine


class Settings(BaseSettings):
    """Configurações do agente, carregadas do .env."""

    # APIs externas
    openrouter_api_key: str
    telegram_bot_token: str
    telegram_chat_id: str

    # Banco de dados
    database_url: str = "sqlite+aiosqlite:///marketing_agent.db"

    # Shopee (opcionais — agente funciona sem)
    shopee_api_app_id: str = ""
    shopee_api_secret: str = ""

    # FFmpeg (vazio = detecta automaticamente via PATH)
    ffmpeg_path: str = ""

    # Edição de vídeo com IA (desativado por padrão)
    enable_video_editing: bool = False
    whisper_model: str = "tiny"

    # Diretórios
    video_output_dir: str = "videos"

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

    # Limite de tamanho do vídeo para Telegram (MB)
    max_video_size_mb: int = 50

    # Modelo LLM (usado apenas para copy/legenda)
    llm_model: str = "openai/gpt-4o-mini"

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()

# --- Caminho global do FFmpeg (resolvido no setup) ---
FFMPEG_EXECUTABLE: str = "ffmpeg"


def setup_ffmpeg():
    """Configura o FFmpeg, com fallback para imageio-ffmpeg.

    Armazena o caminho completo do executável em FFMPEG_EXECUTABLE
    para uso pelo video_editor e yt-dlp.
    """
    global FFMPEG_EXECUTABLE

    # 1. Tenta o path configurado no .env
    if settings.ffmpeg_path:
        os.environ["PATH"] = settings.ffmpeg_path + os.pathsep + os.environ.get("PATH", "")

    # 2. Tenta encontrar 'ffmpeg' no PATH do sistema
    ffmpeg_location = shutil.which("ffmpeg")
    if ffmpeg_location:
        FFMPEG_EXECUTABLE = ffmpeg_location
        logger.info(f"FFmpeg encontrado no PATH: {ffmpeg_location}")
        return

    # 3. Fallback: usa o FFmpeg embutido no imageio-ffmpeg
    try:
        import imageio_ffmpeg
        ffmpeg_location = imageio_ffmpeg.get_ffmpeg_exe()
        if ffmpeg_location and os.path.isfile(ffmpeg_location):
            FFMPEG_EXECUTABLE = ffmpeg_location
            # Adiciona o diretório ao PATH para que yt-dlp também encontre
            ffmpeg_dir = os.path.dirname(ffmpeg_location)
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
            logger.info(f"FFmpeg encontrado via imageio-ffmpeg: {ffmpeg_location}")
            return
    except ImportError:
        pass

    # 4. Nenhum encontrado
    logger.error(
        "FFmpeg não encontrado. Instale FFmpeg, defina FFMPEG_PATH no .env, "
        "ou instale imageio-ffmpeg (pip install imageio-ffmpeg). "
        "No Docker, FFmpeg é instalado automaticamente."
    )
    sys.exit(1)


# --- Engine do banco ---
engine = create_async_engine(settings.database_url, echo=False)

# --- Diretórios ---
os.makedirs(settings.video_output_dir, exist_ok=True)
