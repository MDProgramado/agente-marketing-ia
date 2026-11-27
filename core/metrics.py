"""Job de métricas: fecha o ciclo post → pedido → comissão.

A cada ``METRICS_INTERVAL_HOURS`` consulta o ``conversionReport`` da Shopee
dos últimos ``METRICS_LOOKBACK_DAYS`` dias e:

  1. faz upsert de cada conversão em ``affiliate_conversion`` (chave: id da
     Shopee), atribuindo-a ao post pelo sub_id ``p<post_id>`` que vem em
     ``utmContent``. Rodar de novo atualiza status/comissão, sem duplicar;
  2. recalcula ``product_performance`` (pedidos, itens, comissão) de cada
     post a partir de TODAS as conversões gravadas, com nicho e canal do post.

Limitação: o conversionReport não traz cliques, então ``clicks`` continua 0
enquanto não houver uma fonte de cliques na API.
"""
from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from typing import Any

from loguru import logger
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import AffiliateConversion, ProductPerformance, ScheduledPost
from services.shopee import ShopeeAPIError, ShopeeService

_POST_SUB_ID = re.compile(r"^p(\d+)$")


def post_id_from_utm(utm_content: str | None) -> int | None:
    """``"tg-pet-p42"`` → 42. sub_ids são alfanuméricos, então '-' só separa."""
    for token in (utm_content or "").split("-"):
        match = _POST_SUB_ID.match(token.strip())
        if match:
            return int(match.group(1))
    return None


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _summarize(node: dict[str, Any]) -> tuple[int, int, float]:
    """(pedidos, itens, comissão líquida) de uma conversão."""
    orders = [o for o in node.get("orders") or [] if isinstance(o, dict)]
    items = sum(
        int(_to_float(i.get("qty")) or 1)
        for o in orders
        for i in o.get("items") or []
        if isinstance(i, dict)
    )
    commission = node.get("netCommission")
    if commission is None:
        commission = node.get("totalCommission")
    return len(orders), items, _to_float(commission)


class MetricsJob:
    """Atualiza cliques/pedidos/comissão por post, nicho e canal."""

    def __init__(self, shopee: ShopeeService):
        self.shopee = shopee

    async def run_once(self, days: int | None = None) -> int:
        """Executa uma coleta. Retorna o número de conversões atribuídas a posts."""
        nodes = await self.shopee.conversion_report(days or settings.metrics_lookback_days)
        now = datetime.now(timezone.utc)
        attributed = 0
        touched: set[int] = set()

        async with AsyncSession(engine) as session:
            for node in nodes:
                conversion_id = str(node.get("conversionId") or "")
                if not conversion_id:
                    continue
                utm = str(node.get("utmContent") or "")
                post_id = post_id_from_utm(utm)
                orders, items, commission = _summarize(node)
                purchase = node.get("purchaseTime")
                purchase_dt = (
                    datetime.fromtimestamp(int(purchase), timezone.utc) if purchase else None
                )

                row = await session.get(AffiliateConversion, conversion_id)
                if row is None:
                    row = AffiliateConversion(conversion_id=conversion_id)
                    session.add(row)
                row.post_id = post_id
                row.utm_content = utm
                row.orders = orders
                row.items_sold = items
                row.net_commission = commission
                row.purchase_time = purchase_dt
                row.updated_at = now
                if post_id is not None:
                    attributed += 1
                    touched.add(post_id)
            await session.flush()

            for post_id in touched:
                await self._refresh_performance(session, post_id, now)
            await session.commit()

        logger.info(f"📊 Métricas: {len(nodes)} conversões lidas, {attributed} atribuídas a posts")
        return attributed

    @staticmethod
    async def _refresh_performance(session: AsyncSession, post_id: int, now: datetime) -> None:
        post = await session.get(ScheduledPost, post_id)
        if post is None:
            logger.warning(f"Conversão atribuída ao post {post_id}, que não existe no banco")
            return
        totals = (await session.execute(
            select(
                func.coalesce(func.sum(AffiliateConversion.orders), 0),
                func.coalesce(func.sum(AffiliateConversion.items_sold), 0),
                func.coalesce(func.sum(AffiliateConversion.net_commission), 0.0),
            ).where(AffiliateConversion.post_id == post_id)
        )).one()

        perf = (await session.execute(
            select(ProductPerformance).where(ProductPerformance.post_id == post_id)
        )).scalars().first()
        if perf is None:
            perf = ProductPerformance(
                post_id=post_id,
                product_name=post.product_name,
                source_url=post.affiliate_link,
                posted_at=post.posted_at or post.created_at,
            )
            session.add(perf)
        perf.niche = post.niche
        perf.channel_id = post.channel_id
        perf.orders = int(totals[0])
        perf.items_sold = int(totals[1])
        perf.commission_earned = round(float(totals[2]), 2)
        perf.last_updated = now

    async def run_loop(self) -> None:
        while True:
            try:
                await self.run_once()
            except ShopeeAPIError as exc:
                logger.error(f"Métricas: Shopee recusou o relatório: {exc}")
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Métricas: erro inesperado: {exc}")
            await asyncio.sleep(settings.metrics_interval_hours * 3600)
