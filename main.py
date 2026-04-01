import asyncio
import json
import random
import os
from loguru import logger
from datetime import datetime, timedelta, timezone
from typing import List, Literal, Optional
import httpx
import instructor
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlmodel import Field as DBField, SQLModel, select, desc
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from tenacity import retry, stop_after_attempt, wait_exponential
import urllib.parse
import yt_dlp






# --- 1. CONFIGURAÇÃO ---
VIDEO_OUTPUT_DIR = "videos"
os.makedirs(VIDEO_OUTPUT_DIR, exist_ok=True)

class Settings(BaseSettings):
    serper_api_key: str
    openrouter_api_key: str  
    telegram_bot_token: str
    telegram_chat_id: str
    database_url: str = "sqlite+aiosqlite:///marketing_agent.db"
    
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
engine = create_async_engine(settings.database_url, echo=False)

# --- 2. BANCO DE DADOS ---
class SentProduct(SQLModel, table=True):
    id: Optional[int] = DBField(default=None, primary_key=True)
    product_name: str = DBField(index=True)
    virality_score: int
    sent_at: datetime = DBField(default_factory=lambda: datetime.now(timezone.utc))

async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

# --- 3. MODELOS DE DADOS ---
class ProductOpportunity(BaseModel):
    product_name: str = Field(..., description="Nome curto do produto.")
    virality_score: int = Field(..., ge=0, le=100)
    target_audience: str
    marketing_hook: str
    visual_prompt: str = Field(..., description="Prompt visual em INGLÊS. Detalhado, cinematic, 8k.")
    hashtags: List[str]
    source_url: Optional[str] = Field(None, description="URL do produto se encontrada.")

class MarketAnalysisResult(BaseModel):
    top_opportunities: List[ProductOpportunity]
    market_mood: Literal["Alta Demanda", "Saturado", "Emergente", "Estável"]
    strategy_advice: str

# --- 4. LISTA DE NICHOS (Rotação) ---
NICHE_QUERIES = [
    "gadgets cozinha viral tiktok",
    "acessórios setup gamer rgb barato",
    "organizadores casa inteligentes",
    "produtos limpeza satisfatoria",
    "brinquedos pets interativos",
    "ferramentas multifuncionais diy",
    "acessórios carro viagem conforto"
]

# --- 5. LÓGICA DE VÍDEO (Video Factory) ---
import os
from loguru import logger


def create_video_from_image(image_path: str, output_path: str, duration: int = 5, fps: int = 24) -> bool:
    """
    Converte uma imagem em vídeo MP4.

    Args:
        image_path: Caminho para o arquivo de imagem (JPEG/PNG).
        output_path: Caminho onde o vídeo será salvo (deve terminar com .mp4).
        duration: Duração do vídeo em segundos.
        fps: Quadros por segundo.

    Returns:
        True se o vídeo foi criado com sucesso, False caso contrário.
    """
    # Verifica se a imagem existe
    if not os.path.exists(image_path):
        logger.error(f"Arquivo de imagem não encontrado: {image_path}")
        return False

    # Verifica se o diretório de saída existe; tenta criar se não existir
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir, exist_ok=True)
            logger.debug(f"Diretório de saída criado: {output_dir}")
        except OSError as e:
            logger.error(f"Falha ao criar diretório {output_dir}: {e}")
            return False


# --- 6. O AGENTE ---
class MarketingAgent:
    def __init__(self):
        self.http_client = httpx.AsyncClient(timeout=40.0, follow_redirects=True)
        self.reasoning_client = instructor.from_openai(
            AsyncOpenAI(
                api_key=settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1"
            ),
            mode=instructor.Mode.JSON
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def search_trends(self, query: str) -> dict:
        logger.info(f"🔍 [COLETA] Google Trends: '{query}'")
        url = "https://google.serper.dev/search"
        payload = json.dumps({"q": query, "gl": "br", "hl": "pt-br", "num": 8, "tbs": "qdr:m"})
        headers = {'X-API-KEY': settings.serper_api_key, 'Content-Type': 'application/json'}
        response = await self.http_client.post(url, headers=headers, content=payload)
        response.raise_for_status()
        return response.json()

    async def analyze_market(self, search_data: dict) -> MarketAnalysisResult:
        logger.info("🧠 [ANÁLISE] Processando via LLM...")
        organic = search_data.get("organic", [])
        if not organic:
            return MarketAnalysisResult(top_opportunities=[], market_mood="Estável", strategy_advice="N/A")

        snippets = "\n".join([f"- {item.get('title')} (Link: {item.get('link')}): {item.get('snippet')}" for item in organic])

        try:
            result = await self.reasoning_client.chat.completions.create(
                model="openai/gpt-4o-mini",
                response_model=MarketAnalysisResult,
                messages=[
                    {"role": "system", "content": "Você é um Caçador de Produtos Virais. Identifique produtos físicos."},
                    {"role": "user", "content": f"Analise estes resultados. Extraia o produto e a URL de venda:\n{snippets}"}
                ],
            )
            return result
        except Exception as e:
            logger.error(f"Falha na análise LLM: {e}")
            # Retorna uma análise vazia para não quebrar o fluxo
            return MarketAnalysisResult(top_opportunities=[], market_mood="Estável", strategy_advice="Erro na LLM")

    async def send_alert(self, product: ProductOpportunity, video_path: str, custom_caption: str = None):
        """
        Envia uma mensagem de alerta no Telegram com o vídeo (se existir).
        O vídeo não é deletado após o envio.
        """
        base_url = f"https://api.telegram.org/bot{settings.telegram_bot_token}"
        link = f"\n🔗 [Ver Oferta]({product.source_url})" if product.source_url else ""
        caption = (
            f"🎬 **{product.product_name.upper()}**\n"
            f"🔥 Score: {product.virality_score}/100\n\n"
            f"🎯 {product.marketing_hook}\n"
            f"🏷️ `{' '.join(product.hashtags[:5])}`"
            f"{link}"
        )

        try:
            if video_path and os.path.exists(video_path):
                logger.info("📤 Enviando VÍDEO para o Telegram...")
                with open(video_path, "rb") as v:
                    await self.http_client.post(
                        f"{base_url}/sendVideo",
                        data={"chat_id": settings.telegram_chat_id, "caption": caption, "parse_mode": "Markdown"},
                        files={"video": v},
                        timeout=120.0
                    )
                # NÃO REMOVEMOS O VÍDEO AQUI – ele fica salvo para uso manual
            else:
                logger.warning("Nenhum vídeo válido para enviar.")

            logger.success(f"✅ Alerta enviado: {product.product_name}")
        except Exception as e:
            logger.error(f"Erro Telegram: {e}")

    async def check_memory(self, product_name: str) -> bool:
        async with AsyncSession(engine) as session:
            result = await session.execute(select(SentProduct).where(SentProduct.product_name == product_name))
            if result.scalars().first():
                logger.info(f"🚫 [SKIP] Já enviado: {product_name}")
                return True
            return False

    async def save_memory(self, product: ProductOpportunity):
        async with AsyncSession(engine) as session:
            session.add(SentProduct(product_name=product.product_name, virality_score=product.virality_score))
            await session.commit()
    
    async def search_product_videos(self, product_name: str, max_results: int = 3) -> Optional[str]:
        """Busca e baixa vídeo do produto."""
        logger.info(f"🔍 [VÍDEO] Buscando vídeos para: {product_name}")
        query = f"{product_name} review demo unboxing"
        url = "https://google.serper.dev/videos"
        headers = {"X-API-KEY": settings.serper_api_key, "Content-Type": "application/json"}
        payload = json.dumps({"q": query, "gl": "br", "hl": "pt-br", "num": max_results})

        try:
            response = await self.http_client.post(url, headers=headers, content=payload)
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            logger.error(f"Falha ao buscar vídeos na Serper: {e}")
            return None

        videos = data.get("videos", [])
        if not videos:
            logger.warning(f"Nenhum vídeo encontrado para {product_name}")
            return None

        video_url = videos[0].get("link")
        if not video_url:
            logger.warning("URL do vídeo não encontrada na resposta")
            return None

        logger.info(f"🎥 Vídeo encontrado: {video_url}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c for c in product_name if c.isalnum() or c in " ._-").replace(" ", "_")[:50]
        output_filename = f"{safe_name}_{timestamp}.mp4"
        output_path = os.path.join(VIDEO_OUTPUT_DIR, output_filename)

        loop = asyncio.get_running_loop()
        try:
            success = await loop.run_in_executor(None, self._download_video_sync, video_url, output_path)
            if success and os.path.exists(output_path):
                logger.success(f"✅ Vídeo baixado: {output_path}")
                return os.path.abspath(output_path)
            else:
                logger.error("Falha no download do vídeo")
                return None
        except Exception as e:
            logger.error(f"Erro ao baixar vídeo: {e}")
            return None

    def _download_video_sync(self, url: str, output_path: str) -> bool:
        """Síncrono: baixa vídeo com yt-dlp."""
        try:
            ydl_opts = {
                'outtmpl': output_path,
                'format': 'best[height<=720]',
                'quiet': True,
                'no_warnings': True,
                'extract_flat': False,
                'restrictfilenames': True,
                'writesubtitles': False,
                'writeautomaticsub': False,
                'subtitlesformat': 'srt',
                'subtitleslangs': ['pt'],
                'postprocessors': [{'key': 'FFmpegVideoConvertor', 'preferedformat': 'mp4'}],
                'noplaylist': True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            return True
        except Exception as e:
            logger.error(f"yt-dlp error: {e}")
            return False

    async def generate_caption(self, product: ProductOpportunity, tone: str = "entusiasmado") -> str:
        """
        Gera uma legenda criativa para o vídeo do produto, pronta para postagem.

        Args:
            product: Objeto ProductOpportunity com informações do produto.
            tone: Tom da legenda (ex.: "entusiasmado", "humorístico", "informativo").

        Returns:
            String com a legenda formatada, incluindo emojis e hashtags.
        """
        logger.info(f"✍️ [LEGENDA] Gerando legenda para {product.product_name}")

        try:
            # Prepara o prompt para o LLM
            prompt = f"""
            Produto: {product.product_name}
            Score de viralidade: {product.virality_score}/100
            Público-alvo: {product.target_audience}
            Gancho de marketing: {product.marketing_hook}
            Hashtags sugeridas: {' '.join(product.hashtags[:5])}

            Gere uma legenda em português para este produto. A legenda deve:
            - Ter até 200 caracteres.
            - Usar emojis relevantes.
            - Incluir um call-to-action (ex.: "Corre que é sucesso!").
            - Incorporar as hashtags no final.
            - Tom: {tone}.

            Retorne apenas a legenda, sem explicações adicionais.
            """

            # Usa o cliente instructor para obter uma resposta simples (não estruturada)
            response = await self.reasoning_client.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Você é um redator criativo especializado em marketing para redes sociais. Suas legendas são curtas, impactantes e usam linguagem jovem."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=150
            )

            caption = response.choices[0].message.content.strip()
            logger.success(f"✅ Legenda gerada: {caption[:80]}...")
            return caption

        except Exception as e:
            logger.error(f"Falha ao gerar legenda: {e}")
            # Retorna uma legenda padrão em caso de erro
            return f"🔥 {product.product_name.upper()} imperdível! {product.marketing_hook}\n\n{''.join(product.hashtags[:5])}"


    async def run(self):
        topic = random.choice(NICHE_QUERIES)
        logger.info(f"🎲 Sorteio: {topic}")
        try:
            data = await self.search_trends(topic)
            analysis = await self.analyze_market(data)


            for item in analysis.top_opportunities:
                if await self.check_memory(item.product_name):
                    continue
                if item.virality_score < 75:
                    continue

                # Busca e baixa vídeo real do produto
                video_path = await self.search_product_videos(item.product_name)
                if video_path:
                    logger.info(f"📹 Vídeo baixado e disponível em: {video_path}")
                    caption = await self.generate_caption(item, tone="entusiasmado")

                    caption_file = video_path.replace(".mp4", ".txt")

                    with open(caption_file, "w", encoding="utf-8") as f:
                    f.write(caption)
                    logger.info(f"📝 Legenda salva em: {caption_file}")
                    # Envia alerta no Telegram (opcional) – não deleta o arquivo
                    await self.send_alert(item, video_path, custom_caption=caption)
                else:
                    logger.warning(f"Nenhum vídeo encontrado para {item.product_name}, pulando.")
                    continue

                await self.save_memory(item)
                await asyncio.sleep(5)

        except Exception as e:
            logger.error(f"Falha no ciclo: {e}")
            topic = random.choice(NICHE_QUERIES)
            logger.info(f"🎲 Sorteio: {topic}")
            try:
                data = await self.search_trends(topic)
                analysis = await self.analyze_market(data)

                for item in analysis.top_opportunities:
                    if await self.check_memory(item.product_name):
                        continue
                    if item.virality_score < 75:
                        continue

                    # Prioriza download de vídeo real
                    video_path = await self.search_product_videos(item.product_name)
                    if video_path:
                        logger.info(f"📹 Vídeo disponível em: {video_path}")
                        # Se quiser enviar ao Telegram (opcional), faça:
                        await self.send_alert(item, None, video_path)
                    else:
                        logger.warning("Nenhum vídeo encontrado, pulando produto")
                        continue

                    await self.save_memory(item)
                    await asyncio.sleep(5)

            except Exception as e:
                logger.error(f"Falha no ciclo: {e}")

    async def start_loop(self):
        await init_db()
        logger.info("🚀 AGENTE DE VÍDEO (RAILWAY) - ATIVO")
        try:
            while True:
                try:
                    await self.run()
                except asyncio.CancelledError:
                    logger.info("Loop interrompido manualmente. Encerrando...")
                    raise
                except Exception as e:
                    logger.error(f"Erro no ciclo principal: {e}")
                    logger.info("Aguardando 1 minuto antes de tentar novamente...")
                    await asyncio.sleep(60)
                logger.info("💤 Dormindo 6h...")
                await asyncio.sleep(6 * 3600)
        except asyncio.CancelledError:
            logger.info("Agente encerrado pelo usuário.")
        finally:
            # Fecha o cliente HTTP para liberar recursos
            await self.http_client.aclose()

if __name__ == "__main__":
    import asyncio

    async def main():
        agent = MarketingAgent()
        await agent.start_loop()   # loop infinito: busca, analisa, baixa vídeos

    asyncio.run(main())