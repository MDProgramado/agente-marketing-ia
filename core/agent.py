"""Agente de Marketing — Orquestrador principal."""
import asyncio
import os
import random
import glob
import time
from datetime import datetime, timedelta, timezone
from typing import Set

import httpx
import instructor
from loguru import logger
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import SQLModel

from config.settings import settings, engine, setup_ffmpeg
from config.niches import NICHE_QUERIES
from models.db import SentProduct, ProductPerformance, ScheduledPost
from models.schemas import ProductOpportunity
from services.search import SearchService
from services.analysis import AnalysisService
from services.video import VideoService
from services.video_editor import VideoEditorService
from services.caption import CaptionService
from services.telegram import TelegramService
from services.shopee import ShopeeAPIError, ShopeeService
from core.scheduler import SchedulerService


class MarketingAgent:
    """Agente autônomo de marketing de afiliados para a Shopee.

    Orquestra todos os serviços: busca, análise, vídeo, legenda,
    afiliados, Telegram e agendamento.
    """

    def __init__(self):
        # --- Clientes compartilhados ---
        self.http_client = httpx.AsyncClient(timeout=40.0, follow_redirects=True)

        self.openai_client = AsyncOpenAI(
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
        )

        self.reasoning_client = instructor.from_openai(
            AsyncOpenAI(
                api_key=settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
            ),
            mode=instructor.Mode.JSON,
        )

        # --- Serviços ---
        self.search = SearchService(self.http_client)
        self.analysis = AnalysisService(self.reasoning_client, settings.llm_model)
        self.video = VideoService(self.search)
        self.video_editor = VideoEditorService(self.reasoning_client, settings.llm_model)
        self.caption = CaptionService(self.openai_client, settings.llm_model)
        self.telegram = TelegramService(self.http_client)
        self.shopee = ShopeeService()
        self.scheduler = SchedulerService(self.telegram)

        # --- Rate limiting ---
        self.serper_semaphore = asyncio.Semaphore(settings.max_concurrent_serper)

    # --- Memória de produtos ---
    async def _check_memory(self, product_name: str) -> bool:
        """Verifica se o produto já foi enviado."""
        from sqlmodel import select
        async with AsyncSession(engine) as session:
            result = await session.execute(
                select(SentProduct).where(SentProduct.product_name == product_name)
            )
            if result.scalars().first():
                logger.info(f"🚫 [SKIP] Já enviado: {product_name}")
                return True
            return False

    async def _save_memory(self, product: ProductOpportunity):
        """Registra produto como enviado."""
        async with AsyncSession(engine) as session:
            session.add(SentProduct(
                product_name=product.product_name,
                virality_score=product.virality_score,
            ))
            await session.commit()

    async def _save_performance(self, product_name: str, shopee_url: str):
        """Registra produto para acompanhamento de métricas."""
        async with AsyncSession(engine) as session:
            session.add(ProductPerformance(
                product_name=product_name,
                source_url=shopee_url or "",
                posted_at=datetime.now(timezone.utc),
            ))
            await session.commit()
            logger.info(f"📊 Produto registrado para acompanhamento: {product_name}")

    async def _schedule_post(
        self, product_name: str, video_path: str,
        caption_file: str, affiliate_link: str, hours_delay: int = 2,
    ):
        """Agenda um post para publicação futura."""
        scheduled_time = datetime.now(timezone.utc) + timedelta(hours=hours_delay)
        async with AsyncSession(engine) as session:
            session.add(ScheduledPost(
                product_name=product_name,
                video_path=video_path,
                caption_file=caption_file,
                affiliate_link=affiliate_link or "",
                scheduled_time=scheduled_time,
            ))
            await session.commit()
        logger.info(f"📅 Post agendado para {scheduled_time} - {product_name}")

    # --- Limpeza de vídeos antigos ---
    async def _cleanup_old_videos(self, max_age_days: int = 7):
        """Remove vídeos com mais de N dias da pasta de saída."""
        now = time.time()
        max_age_secs = max_age_days * 86400
        removed = 0

        for filepath in glob.glob(os.path.join(settings.video_output_dir, "*.mp4")):
            try:
                if now - os.path.getmtime(filepath) > max_age_secs:
                    os.remove(filepath)
                    removed += 1
            except OSError:
                pass

        # Também limpa arquivos .txt e .url associados
        for ext in ("*.txt", "*.url"):
            for filepath in glob.glob(os.path.join(settings.video_output_dir, ext)):
                try:
                    if now - os.path.getmtime(filepath) > max_age_secs:
                        os.remove(filepath)
                        removed += 1
                except OSError:
                    pass

        if removed > 0:
            logger.info(f"🧹 Limpeza: {removed} arquivos antigos removidos.")

    # --- Resolução de link de afiliado ---
    async def _resolve_affiliate_link(self, product: ProductOpportunity) -> str:
        """Busca URL na Shopee e gera link de afiliado. Nunca devolve URL crua."""
        shopee_url = await self.search.find_shopee_product_url(product.product_name)
        if not shopee_url:
            shopee_url = product.source_url

        if not shopee_url:
            return ""

        if self.shopee.is_available:
            try:
                affiliate_url = await self.shopee.generate_affiliate_link(shopee_url)
            except ShopeeAPIError as exc:
                logger.error(
                    f"Falha ao gerar link de afiliado para {product.product_name}: {exc}"
                )
                return ""
            if affiliate_url:
                return affiliate_url

        return ""

    # --- Ciclo principal ---
    async def run(self):
        """Executa um ciclo completo: sorteia nicho → busca → analisa → processa."""
        topic = random.choice(NICHE_QUERIES)
        logger.info(f"🎲 Sorteio: {topic}")
        downloaded_urls: Set[str] = set()

        # 1. Busca e análise
        data = await self.search.search_trends(topic)
        analysis = await self.analysis.analyze_market(data)

        if not analysis.top_opportunities:
            logger.warning("Nenhuma oportunidade encontrada.")
            return

        # 2. Processa cada oportunidade
        for item in analysis.top_opportunities:
            try:
                await self._process_product(item, downloaded_urls)
            except Exception as e:
                logger.error(f"Erro ao processar {item.product_name}: {e}")
                continue

    async def _process_product(self, item: ProductOpportunity, downloaded_urls: Set[str]):
        """Processa um único produto: vídeo, legenda, link, agendamento."""
        # Filtros
        if await self._check_memory(item.product_name):
            return
        if item.virality_score < settings.min_virality_score:
            return

        # Download do vídeo
        result = await self.video.search_and_download(item.product_name)
        if not result:
            return

        video_path, video_url = result

        # Deduplicação de URL
        if video_url in downloaded_urls:
            logger.warning(f"URL duplicada ignorada: {video_url}")
            return
        downloaded_urls.add(video_url)

        logger.info(f"📹 Vídeo baixado: {video_path}")

        # Edição automática (se ativada)
        edited_path = await self.video_editor.edit_video(video_path)
        final_video = edited_path or video_path

        # Geração de legenda
        caption = await self.caption.generate(item, tone="entusiasmado")
        caption_file = final_video.replace(".mp4", ".txt")
        with open(caption_file, "w", encoding="utf-8") as f:
            f.write(caption)
        logger.info(f"📝 Legenda salva em: {caption_file}")

        # Link de afiliado (obrigatório: não posta sem link da API oficial)
        shopee_url = await self._resolve_affiliate_link(item)
        item.source_url = shopee_url

        if not shopee_url:
            logger.warning(
                f"Produto '{item.product_name}' sem link de afiliado: não será postado"
            )
            return

        url_file = final_video.replace(".mp4", ".url")
        with open(url_file, "w", encoding="utf-8") as f:
            f.write(shopee_url)
        logger.info(f"🔗 Link salvo em: {url_file}")

        # Agendamento
        await self._schedule_post(
            product_name=item.product_name,
            video_path=final_video,
            caption_file=caption_file,
            affiliate_link=shopee_url,
            hours_delay=2,
        )

        # Performance tracking
        await self._save_performance(item.product_name, shopee_url)

        # Alerta imediato no Telegram
        await self.telegram.send_video(item, final_video, custom_caption=caption)

        # Salvar na memória
        await self._save_memory(item)

        await asyncio.sleep(5)

    # --- Loop do agente ---
    async def start(self):
        """Inicia o agente com scheduler em background."""
        # Setup
        setup_ffmpeg()
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)

        logger.info("🚀 AGENTE DE MARKETING DE AFILIADOS — ATIVO")

        # Scheduler em background
        scheduler_task = asyncio.create_task(self.scheduler.run_loop())

        try:
            while True:
                try:
                    # Limpeza periódica de vídeos antigos
                    await self._cleanup_old_videos()

                    # Ciclo principal
                    await self.run()

                except asyncio.CancelledError:
                    logger.info("Loop interrompido. Encerrando...")
                    raise
                except Exception as e:
                    logger.error(f"Erro no ciclo principal: {e}")
                    logger.info("Aguardando 1 minuto antes de tentar novamente...")
                    await asyncio.sleep(60)
                    continue

                logger.info(f"💤 Dormindo {settings.cycle_interval_hours}h...")
                await asyncio.sleep(settings.cycle_interval_hours * 3600)

        except asyncio.CancelledError:
            logger.info("Agente encerrado pelo usuário.")
        finally:
            scheduler_task.cancel()
            await self.http_client.aclose()
            logger.info("🔒 Recursos liberados. Agente finalizado.")
