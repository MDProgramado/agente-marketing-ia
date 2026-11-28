"""Agente de Marketing — Orquestrador principal.

Fluxo:
  1. Descobre produtos via API da Shopee (productOfferV2 por keyword do nicho).
  2. Calcula score determinístico a partir de dados reais.
  3. Avalia a regra de promoção real (preço X% abaixo da mediana recente) e
     grava o preço em price_history.
  4. Gera link curto de afiliado pela API oficial; sem link, não posta.
  5. Usa o LLM só para a frase de copy; a legenda final é montada em código.
  6. Agenda o post. Quem publica no Telegram é o SchedulerService.
"""
from __future__ import annotations

import asyncio
import json
import random
from datetime import UTC, datetime

import httpx
from loguru import logger
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.niches import NICHES
from config.settings import engine, settings
from core.metrics import MetricsJob
from core.scheduler import SchedulerService
from models.db import ScheduledPost, SentProduct
from models.migrations import run_migrations
from models.schemas import ProductOpportunity
from services.caption import CaptionService, build_post_caption
from services.scoring import calculate_score, capture_price, get_recent_prices, is_real_promotion
from services.shopee import ShopeeAPIError, ShopeeService
from services.telegram import TelegramService


class ConfigError(RuntimeError):
    """Configuração obrigatória ausente ou inválida."""


class MarketingAgent:
    """Agente autônomo de marketing de afiliados para a Shopee."""

    def __init__(self):
        if not settings.telegram_channels:
            hint = (
                " TELEGRAM_CHAT_ID foi substituído por TELEGRAM_CHANNELS."
                if settings.telegram_chat_id
                else ""
            )
            raise ConfigError(
                'TELEGRAM_CHANNELS é obrigatório: JSON {"nicho": "chat_id"}, '
                f"nichos válidos: {sorted(NICHES)}.{hint}"
            )
        self.http_client = httpx.AsyncClient(timeout=40.0, follow_redirects=True)
        openai_client = AsyncOpenAI(
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        # Lança ShopeeAPIError se as credenciais estiverem ausentes.
        self.shopee = ShopeeService()
        self.caption = CaptionService(openai_client, settings.llm_model)
        self.telegram = TelegramService(self.http_client)
        self.scheduler = SchedulerService(self.telegram)
        self.metrics = MetricsJob(self.shopee)

    # --- Memória de produtos (dedup por item_id da Shopee) ---
    async def _check_memory(self, product: ProductOpportunity) -> bool:
        """True se o item já foi agendado/enviado."""
        async with AsyncSession(engine) as session:
            result = await session.execute(
                select(SentProduct.id).where(SentProduct.item_id == product.item_id)
            )
            if result.first():
                logger.info(f"🚫 [SKIP] Já enviado: {product.product_name} ({product.item_id})")
                return True
            return False

    # --- Preço e promoção ---
    async def _is_promotion(self, product: ProductOpportunity) -> bool:
        if not product.item_id or product.price is None:
            return False
        recent = await get_recent_prices(product.item_id)
        return is_real_promotion(product.item_id, float(product.price), recent)

    async def _record_price(self, product: ProductOpportunity) -> None:
        if product.item_id and product.price is not None:
            await capture_price(product.item_id, float(product.price))

    # --- Canal ---
    @staticmethod
    def _channel_for(niche: str | None) -> str | None:
        """Canal do nicho; um produto só vai para o canal do seu nicho."""
        return settings.telegram_channels.get(niche or "")

    @staticmethod
    def _sub_ids(niche: str | None, post_id: int | str) -> list[str]:
        """sub_ids do link: canal, nicho e post (o post_id fecha a atribuição)."""
        return ["tg", niche or "geral", f"p{post_id}"]

    # --- Link de afiliado (API oficial, nunca URL crua) ---
    async def _resolve_affiliate_link(self, product: ProductOpportunity, sub_ids: list[str]) -> str:
        """Link curto gerado pela API oficial a partir do productLink, ou ''."""
        if not product.product_link:
            return ""
        try:
            return await self.shopee.generate_short_link(product.product_link, sub_ids) or ""
        except ShopeeAPIError as exc:
            logger.error(f"Shopee recusou o link de {product.product_name}: {exc}")
            return ""

    # --- Agendamento ---
    async def _create_draft(self, product: ProductOpportunity, channel_id: str) -> int:
        """Cria o post em ``draft`` para obter o id usado no sub_id."""
        async with AsyncSession(engine) as session:
            post = ScheduledPost(
                product_name=product.product_name,
                item_id=product.item_id,
                shop_id=product.shop_id,
                niche=product.niche,
                channel_id=channel_id,
                price=product.price,
                image_url=product.image or "",
                scheduled_time=datetime.now(UTC),
                status="draft",
            )
            session.add(post)
            await session.commit()
            await session.refresh(post)
            return int(post.id)

    async def _finish_post(
        self,
        post_id: int,
        product: ProductOpportunity,
        *,
        status: str,
        sub_ids: list[str],
        caption: str = "",
        affiliate_link: str = "",
    ) -> None:
        """Fecha o draft: ``pending`` (+ registro de dedup) ou ``link_refused``."""
        async with AsyncSession(engine) as session:
            post = await session.get(ScheduledPost, post_id)
            post.status = status
            post.sub_ids = json.dumps(sub_ids)
            post.caption = caption
            post.affiliate_link = affiliate_link
            post.scheduled_time = datetime.now(UTC)
            if status == "pending":
                session.add(SentProduct(
                    item_id=product.item_id,
                    product_name=product.product_name,
                    score=product.score,
                    niche=product.niche,
                ))
            await session.commit()

    # --- Processamento de um único produto ---
    async def _process_product(self, product: ProductOpportunity, dry_run: bool = False) -> bool:
        """Processa um produto. Retorna True se ele foi (ou seria) agendado."""
        if not product.item_id:
            logger.info(f"[SKIP] Sem itemId: {product.product_name}")
            return False

        if await self._check_memory(product):
            return False

        if product.score < settings.min_score:
            logger.info(f"📉 [SKIP] Score {product.score} < {settings.min_score}: {product.product_name}")
            return False

        if not product.image:
            logger.info(f"🖼️ [SKIP] Sem imagem: {product.product_name}")
            return False

        if not product.product_link:
            logger.info(f"[SKIP] Sem productLink para gerar link de afiliado: {product.product_name}")
            return False

        channel_id = self._channel_for(product.niche)
        if not channel_id:
            logger.info(f"[SKIP] Nicho '{product.niche}' sem canal configurado")
            return False

        # Promoção avaliada com o histórico ANTERIOR; só depois grava o preço atual.
        promo = await self._is_promotion(product)

        if dry_run:
            sub_ids = self._sub_ids(product.niche, "dryrun")
            link = await self._resolve_affiliate_link(product, sub_ids)
            if not link:
                return False
            caption = build_post_caption(product, await self.caption.generate(product), link, promo)
            logger.info(
                f"[DRY-RUN] Postaria em {channel_id} (nicho {product.niche}): {product.product_name} | "
                f"score {product.score} | promoção={promo} | sub_ids={sub_ids}\n{caption}"
            )
            return True

        await self._record_price(product)
        post_id = await self._create_draft(product, channel_id)
        sub_ids = self._sub_ids(product.niche, post_id)
        link = await self._resolve_affiliate_link(product, sub_ids)
        if not link:
            await self._finish_post(post_id, product, status="link_refused", sub_ids=sub_ids)
            logger.warning(f"Produto '{product.product_name}' sem link de afiliado: não será postado")
            return False

        copy = await self.caption.generate(product, tone="entusiasmado")
        caption = build_post_caption(product, copy, link, promo)
        await self._finish_post(
            post_id, product, status="pending", sub_ids=sub_ids, caption=caption, affiliate_link=link
        )
        logger.info(f"📅 Post {post_id} agendado: {product.product_name} → {channel_id}")
        return True

    @staticmethod
    def _to_opportunity(raw: dict, niche: str | None = None) -> ProductOpportunity:
        return ProductOpportunity(
            niche=niche,
            product_name=raw.get("productName") or "Produto sem nome",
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

    # --- Ciclo principal ---
    async def run(self, dry_run: bool = False) -> int:
        """Um ciclo: descobre → score → promoção → link → copy → agenda."""
        niche = random.choice(sorted(settings.telegram_channels))
        topic = random.choice(NICHES[niche])
        logger.info(f"🎲 Nicho: {niche} | keyword: {topic}")

        try:
            products_raw = await self.shopee.search_products(topic)
        except ShopeeAPIError as exc:
            logger.error(f"Falha ao buscar produtos da Shopee: {exc}")
            return 0

        products: list[ProductOpportunity] = []
        for raw in products_raw:
            try:
                products.append(self._to_opportunity(raw, niche))
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Produto ignorado (dados inválidos): {exc}")

        logger.info(f"🔎 {len(products)} produtos encontrados no nicho '{topic}'")

        # Melhores primeiro; para ao atingir o máximo por ciclo e pula nomes
        # repetidos (o mesmo produto costuma vir de lojas diferentes).
        products.sort(key=lambda p: p.score, reverse=True)
        scheduled = 0
        seen_names: set[str] = set()
        for product in products:
            if scheduled >= settings.max_posts_per_cycle:
                break
            name_key = " ".join(product.product_name.lower().split())
            if name_key in seen_names:
                logger.info(f"[SKIP] Nome repetido no ciclo: {product.product_name}")
                continue
            try:
                if await self._process_product(product, dry_run=dry_run):
                    scheduled += 1
                    seen_names.add(name_key)
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Erro ao processar {product.product_name}: {exc}")

        verb = "simulado(s)" if dry_run else "agendado(s)"
        logger.info(f"✅ Ciclo concluído: {scheduled} produto(s) {verb}.")
        return scheduled

    # --- Loop do agente ---
    async def start(self, dry_run: bool = False):
        """Aplica migrações e roda o ciclo + scheduler em background."""
        async with engine.begin() as conn:
            await conn.run_sync(run_migrations)

        logger.info(
            f"🚀 AGENTE DE MARKETING DE AFILIADOS — ATIVO | nichos com canal: "
            f"{sorted(settings.telegram_channels)}"
        )

        if dry_run:
            try:
                await self.run(dry_run=True)
            finally:
                await self.aclose()
            logger.info("✅ Dry-run concluído.")
            return

        self.scheduler.write_heartbeat()
        scheduler_task = asyncio.create_task(self.scheduler.run_loop())
        metrics_task = asyncio.create_task(self.metrics.run_loop())
        try:
            while True:
                try:
                    await self.run()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.error(f"Erro no ciclo principal: {exc}")
                    await asyncio.sleep(60)
                    continue
                logger.info(f"💤 Dormindo {settings.cycle_interval_hours}h...")
                await asyncio.sleep(settings.cycle_interval_hours * 3600)
        except asyncio.CancelledError:
            logger.info("Agente encerrado pelo usuário.")
        finally:
            scheduler_task.cancel()
            metrics_task.cancel()
            await self.aclose()
            logger.info("🔒 Recursos liberados. Agente finalizado.")

    async def aclose(self) -> None:
        await self.http_client.aclose()
        await self.shopee.aclose()
