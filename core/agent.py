"""Agente de Marketing — Orquestrador principal.

Fluxo atual:
  1. Descobre produtos via API da Shopee (productOfferV2 por nicho).
  2. Calcula score determinístico a partir de dados reais (vendas, nota,
     desconto, comissão).
  3. Verifica regra de promoção real (preço abaixo da mediana dos últimos
     30 dias) e grava o preço em price_history a cada coleta.
  4. Usa o LLM apenas para gerar a copy (legenda).
  5. Gera link de afiliado pela API oficial; nunca posta URL crua.
  6. Agenda o post e envia ao Telegram apenas quando não é ``--dry-run``.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import os
import random
import time
from datetime import datetime, timedelta, timezone
from typing import Optional, Set

import httpx
import instructor
from loguru import logger
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession as SAAsyncSession
from sqlmodel import SQLModel, select

from config.settings import settings, engine, setup_ffmpeg
from config.niches import NICHE_QUERIES
from models.db import PriceHistory, ScheduledPost, SentProduct
from models.schemas import ProductOpportunity
from services.scoring import calculate_score, capture_price, get_recent_prices, is_real_promotion
from services.shopee import ShopeeAPIError, ShopeeService
from services.video import VideoService
from services.caption import CaptionService
from services.telegram import TelegramService
from core.scheduler import SchedulerService


class MarketingAgent:
    """Agente autônomo de marketing de afiliados para a Shopee.

    Orquestra descoberta (Shopee API), score (determinístico), cópia (LLM),
    link de afiliado (API oficial), agendamento e envio ao Telegram.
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

        # --- Serviços (lança ShopeeAPIError se credenciais ausentes) ---
        self.shopee = ShopeeService()
        self.video = VideoService()
        self.caption = CaptionService(self.openai_client, settings.llm_model)
        self.telegram = TelegramService(self.http_client)
        self.scheduler = SchedulerService(self.telegram)

    # --- Memória de produtos ---
    async def _check_memory(self, product_name: str) -> bool:
        """Verifica se o produto já foi enviado."""
        async with SAAsyncSession(engine) as session:
            result = await session.execute(
                select(SentProduct).where(SentProduct.product_name == product_name)
            )
            if result.scalars().first():
                logger.info(f"🚫 [SKIP] Já enviado: {product_name}")
                return True
            return False

    async def _save_memory(self, product: ProductOpportunity):
        """Registra produto como enviado."""
        async with SAAsyncSession(engine) as session:
            session.add(
                SentProduct(product_name=product.product_name, score=product.score)
            )
            await session.commit()

    # --- Preço e promoção ---
    async def _record_price(self, product: ProductOpportunity) -> None:
        """Grava o preço atual no histórico (price_history)."""
        if product.item_id and product.price is not None:
            await capture_price(product.item_id, float(product.price))

    async def _is_promotion(self, product: ProductOpportunity) -> bool:
        """Verifica regra de queda real de preço."""
        if not product.item_id or product.price is None:
            return False
        recent = await get_recent_prices(product.item_id)
        return is_real_promotion(
            product.item_id, float(product.price), recent
        )

    # --- Cópia (único uso do LLM) ---
    async def _generate_copy(self, product: ProductOpportunity) -> str:
        """Gera a legenda do post. Único uso do LLM no pipeline."""
        return await self.caption.generate(product, tone="entusiasmado")

    # --- Link de afiliado (API oficial, nunca URL crua) ---
    async def _resolve_affiliate_link(self, product: ProductOpportunity) -> str:
        """Gera link de afiliado encurtado pela API oficial da Shopee.

        Retorna vazio se não houver offerLink ou se a API recusar gerar o
        link. Nunca devolve URL crua de produto.
        """
        origin = product.product_link
        if not origin:
            return ""

        try:
            affiliate_url = await self.shopee.generate_affiliate_link(origin)
        except ShopeeAPIError as exc:
            logger.error(
                f"Falha ao gerar link de afiliado para {product.product_name}: {exc}"
            )
            return ""
        return affiliate_url or ""

    # --- Agendamento ---
    async def _schedule_post(
        self,
        product_name: str,
        video_path: str,
        caption_file: str,
        affiliate_link: str,
        hours_delay: int = 2,
    ):
        """Agenda um post para publicação futura."""
        scheduled_time = datetime.now(timezone.utc) + timedelta(hours=hours_delay)
        async with SAAsyncSession(engine) as session:
            session.add(
                ScheduledPost(
                    product_name=product_name,
                    video_path=video_path,
                    caption_file=caption_file,
                    affiliate_link=affiliate_link or "",
                    scheduled_time=scheduled_time,
                )
            )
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

        for ext in ("*.txt", ".url"):
            for filepath in glob.glob(os.path.join(settings.video_output_dir, f"*{ext}")):
                try:
                    if now - os.path.getmtime(filepath) > max_age_secs:
                        os.remove(filepath)
                        removed += 1
                except OSError:
                    pass

        if removed > 0:
            logger.info(f"🧹 Limpeza: {removed} arquivos antigos removidos.")

    # --- Processamento de um único produto ---
    async def _process_product(
        self, product: ProductOpportunity, dry_run: bool = False
    ) -> bool:
        """Processa um único produto. Retorna True se deveria ser postado."""
        if await self._check_memory(product.product_name):
            return False

        if product.score < settings.min_score:
            logger.info(
                f"📉 [SKIP] Score {product.score} < {settings.min_score}: {product.product_name}"
            )
            return False

        # Avalia a regra de promoção com o histórico ANTERIOR e só então grava o preço
        promo = await self._is_promotion(product)
        await self._record_price(product)
        promo_tag = "PROMOÇÃO" if promo else "preço normal"
        logger.info(
            f"💰 {product.product_name} — score {product.score} | preço R${product.price} | {promo_tag}"
        )

        # Link de afiliado obrigatório
        affiliate_link = await self._resolve_affiliate_link(product)
        if not affiliate_link:
            logger.warning(
                f"Produto '{product.product_name}' sem link de afiliado: não será postado"
            )
            return False

        if dry_run:
            logger.info(
                f"[DRY-RUN] Postaria: {product.product_name} | score {product.score} | "
                f"promoção={promo} | link={affiliate_link}"
            )
            return True

        # Vídeo (opcional: sem fonte configurada, segue sem vídeo)
        video_result = await self.video.search_and_download(product.product_name)
        video_path = video_result[0] if video_result else ""

        # Edição automática (se ativada)
        from services.video_editor import VideoEditorService

        editor = VideoEditorService(self.reasoning_client, settings.llm_model)
        edited_path = await editor.edit_video(video_path) if video_path else None
        final_video = edited_path or video_path

        # Cópia via LLM
        caption = await self._generate_copy(product)
        caption_file = (final_video or product.product_name).replace(".mp4", ".txt")
        if caption_file.endswith(".txt"):
            with open(caption_file, "w", encoding="utf-8") as f:
                f.write(caption)
        logger.info(f"📝 Legenda salva em: {caption_file}")

        # Salva link em arquivo .url
        url_file = caption_file.replace(".txt", ".url")
        with open(url_file, "w", encoding="utf-8") as f:
            f.write(affiliate_link)
        logger.info(f"🔗 Link salvo em: {url_file}")

        # Agendamento
        await self._schedule_post(
            product_name=product.product_name,
            video_path=final_video,
            caption_file=caption_file,
            affiliate_link=affiliate_link,
            hours_delay=2,
        )

        # Alerta imediato no Telegram
        await self.telegram.send_video(product, final_video, custom_caption=caption)

        # Memória
        await self._save_memory(product)

        await asyncio.sleep(5)
        return True

    # --- Ciclo principal ---
    async def run(self, dry_run: bool = False):
        """Executa um ciclo: descobre produtos (Shopee) → score → promove → posta."""
        topic = random.choice(NICHE_QUERIES)
        logger.info(f"🎲 Nicho: {topic}")

        try:
            products_raw = await self.shopee.search_products(topic)
        except ShopeeAPIError as exc:
            logger.error(f"Falha ao buscar produtos da Shopee: {exc}")
            return

        products: list[ProductOpportunity] = []
        for raw in products_raw:
            try:
                product = ProductOpportunity(
                    product_name=raw.get("productName", "Produto sem nome"),
                    score=calculate_score(
                        sales=raw.get("sales"),
                        rating=raw.get("ratingStar"),
                        discount=raw.get("discount"),
                        commission=raw.get("commission"),
                    ),
                    source_url=raw.get("offerLink"),
                    product_link=raw.get("productLink"),
                    price=raw.get("price"),
                    discount=raw.get("discount"),
                    commission=raw.get("commission"),
                    sales=raw.get("sales"),
                    rating=raw.get("ratingStar"),
                    image=raw.get("imageUrl"),
                    shop_id=raw.get("shopId"),
                    item_id=raw.get("itemId"),
                )
                products.append(product)
            except Exception as exc:
                logger.warning(f"Produto ignorado (dados inválidos): {exc}")
                continue

        logger.info(f"🔎 {len(products)} produtos encontrados no nicho '{topic}'")

        posted = 0
        for product in products:
            try:
                if await self._process_product(product, dry_run=dry_run):
                    posted += 1
            except Exception as exc:
                logger.error(f"Erro ao processar {product.product_name}: {exc}")
                continue

        logger.info(f"✅ Ciclo concluído: {posted} produto(s) {'simulado(s)' if dry_run else 'postado(s)'}.")

    # --- Loop do agente ---
    async def start(self, dry_run: bool = False):
        """Inicia o agente com scheduler em background."""
        setup_ffmpeg()
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)

        logger.info("🚀 AGENTE DE MARKETING DE AFILIADOS — ATIVO")

        if dry_run:
            await self._cleanup_old_videos()
            await self.run(dry_run=True)
            logger.info("✅ Dry-run concluído.")
            return

        # Scheduler em background
        scheduler_task = asyncio.create_task(self.scheduler.run_loop())

        try:
            while True:
                try:
                    await self._cleanup_old_videos()
                    await self.run(dry_run=dry_run)
                except asyncio.CancelledError:
                    logger.info("Loop interrompido. Encerrando...")
                    raise
                except Exception as exc:
                    logger.error(f"Erro no ciclo principal: {exc}")
                    logger.info("Aguardando 1 minuto antes de tentar novamente...")
                    await asyncio.sleep(60)
                    continue

                logger.info(f"💤 Dormindo {settings.cycle_interval_hours}h...")
                await asyncio.sleep(settings.cycle_interval_hours * 3600)

        except asyncio.CancelledError:
            logger.info("Agente encerrado pelo usuário.")
        finally:
            if "scheduler_task" in locals():
                scheduler_task.cancel()
            await self.http_client.aclose()
            logger.info("🔒 Recursos liberados. Agente finalizado.")


def main():
    parser = argparse.ArgumentParser(description="Agente de Marketing de Afiliados — Shopee")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Executa um ciclo simulado, imprimi o que postaria sem enviar nada.",
    )
    args = parser.parse_args()
    asyncio.run(MarketingAgent().start(dry_run=args.dry_run))


if __name__ == "__main__":
    main()
