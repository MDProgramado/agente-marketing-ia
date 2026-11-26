"""Cálculo determinístico de score e regra de queda de preço real.

O score é calculado a partir de dados reais da Shopee (vendas, nota,
desconto e comissão) com pesos configuráveis em ``config/settings.py``.
Nunca envolve LLM.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable, Optional

from config.settings import settings
from models.db import PriceHistory


def _clamp(value: float, minimum: float = 0.0, maximum: float = 100.0) -> float:
    return max(minimum, min(maximum, value))


def calculate_score(
    sales: Optional[int] = None,
    rating: Optional[float] = None,
    discount: Optional[float] = None,
    commission: Optional[float] = None,
    *,
    weight_sales: Optional[float] = None,
    weight_rating: Optional[float] = None,
    weight_discount: Optional[float] = None,
    weight_commission: Optional[float] = None,
) -> int:
    """Retorna score determinístico de 0 a 100.

    Cada componente é normalizado para 0-100 e combinado com os pesos
    configurados. Campos ausentes valem 0 nesse componente.
    """
    w_sales = settings.score_weight_sales if weight_sales is None else weight_sales
    w_rating = settings.score_weight_rating if weight_rating is None else weight_rating
    w_discount = (
        settings.score_weight_discount if weight_discount is None else weight_discount
    )
    w_commission = (
        settings.score_weight_commission
        if weight_commission is None
        else weight_commission
    )

    # Vendas: normalização linear com teto em 1000 vendas.
    sales_score = _clamp((sales or 0) / 1000.0 * 100.0) if sales is not None else 0.0

    # Nota: 0-5 mapeado para 0-100.
    rating_score = _clamp((rating or 0) / 5.0 * 100.0) if rating is not None else 0.0

    # Desconto: percentual 0-100 mapeado diretamente.
    discount_score = _clamp(discount or 0) if discount is not None else 0.0

    # Comissão: valor em reais, teto em R$ 50,00 para normalização.
    commission_score = (
        _clamp((commission or 0) / 50.0 * 100.0) if commission is not None else 0.0
    )

    total = (
        sales_score * w_sales
        + rating_score * w_rating
        + discount_score * w_discount
        + commission_score * w_commission
    )
    return int(round(_clamp(total)))


def is_real_promotion(
    product_id: str,
    current_price: float,
    historical_prices: Iterable[float],
    *,
    min_pct: Optional[float] = None,
) -> bool:
    """Verifica se o preço atual está pelo menos X% abaixo da mediana histórica.

    Sem histórico suficiente (menos de 2 preços capturados), retorna False:
    o produto é postado sem a palavra "promoção" ou "queda".
    """
    threshold = (
        settings.price_drop_min_pct if min_pct is None else min_pct
    )
    prices = sorted(float(p) for p in historical_prices if p is not None)
    if len(prices) < 2:
        return False

    median = _median(prices)
    if median <= 0:
        return False

    drop_pct = (median - current_price) / median * 100.0
    return drop_pct >= threshold


def _median(values: list[float]) -> float:
    n = len(values)
    mid = n // 2
    if n % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


async def capture_price(
    product_id: str,
    price: float,
) -> None:
    """Grava um ponto de preço no histórico (tabela price_history)."""
    from sqlalchemy.ext.asyncio import AsyncSession as SAAsyncSession
    from sqlmodel import select

    from config.settings import engine

    async with SAAsyncSession(engine) as session:
        session.add(
            PriceHistory(
                product_id=product_id,
                price=price,
                captured_at=datetime.now(timezone.utc),
            )
        )
        await session.commit()


async def get_recent_prices(
    product_id: str,
    days: Optional[int] = None,
) -> list[float]:
    """Retorna preços capturados nos últimos ``days`` dias."""
    from sqlalchemy.ext.asyncio import AsyncSession as SAAsyncSession
    from sqlmodel import select

    from config.settings import engine

    window = settings.price_history_days if days is None else days
    since = datetime.now(timezone.utc) - timedelta(days=window)
    async with SAAsyncSession(engine) as session:
        result = await session.execute(
            select(PriceHistory.price).where(
                PriceHistory.product_id == product_id,
                PriceHistory.captured_at >= since,
            )
        )
        return [row[0] for row in result.all()]
