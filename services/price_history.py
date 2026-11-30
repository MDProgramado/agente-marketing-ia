"""Histórico de preço próprio: observações diárias e a regra de queda real.

Registro (``record_observations``): para TODO resultado de busca de todo
adapter, antes de qualquer filtro, grava (fonte, item, dia local, preço).
Um registro por item por dia, mantendo o MENOR preço do dia (upsert com índice
único source+product_id+day), tudo numa transação. Dry-run não chama isto.
"""
from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import NamedTuple
from zoneinfo import ZoneInfo

from sqlalchemy import case
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import PriceHistory
from models.offer import Offer


def local_day(dt: datetime | None = None) -> str:
    """Dia local (TIMEZONE) no formato AAAA-MM-DD."""
    return (dt or datetime.now(UTC)).astimezone(ZoneInfo(settings.timezone)).strftime("%Y-%m-%d")


def _insert():
    if engine.dialect.name == "postgresql":  # pragma: no cover - hoje o deploy é SQLite
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    return insert


async def record_observations(
    offers: Iterable[Offer],
    niche: str | None = None,
    now: datetime | None = None,
    niches: dict[tuple[str, str], str | None] | None = None,
) -> int:
    """Grava uma observação por oferta com preço. Retorna quantas entraram no lote."""
    now = now or datetime.now(UTC)
    day = local_day(now)
    best: dict[tuple[str, str], Offer] = {}
    for offer in offers:
        if offer.price_now is None or offer.price_now <= 0:
            continue
        key = (offer.source, offer.item_id)
        if key not in best or offer.price_now < best[key].price_now:
            best[key] = offer
    if not best:
        return 0

    rows = [
        {
            "source": o.source,
            "product_id": o.item_id,
            "shop_id": o.shop_id,
            "niche": (niches or {}).get((o.source, o.item_id), niche),
            "price": float(o.price_now),
            "day": day,
            "captured_at": now,
        }
        for o in best.values()
    ]
    insert = _insert()
    stmt = insert(PriceHistory).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=["source", "product_id", "day"],
        set_={
            # Mantém o menor preço do dia; atualiza o resto só se o preço baixou.
            "price": case((stmt.excluded.price < PriceHistory.price, stmt.excluded.price), else_=PriceHistory.price),
            "captured_at": case(
                (stmt.excluded.price < PriceHistory.price, stmt.excluded.captured_at),
                else_=PriceHistory.captured_at,
            ),
            "niche": case((stmt.excluded.niche.is_not(None), stmt.excluded.niche), else_=PriceHistory.niche),
            "shop_id": case((stmt.excluded.shop_id.is_not(None), stmt.excluded.shop_id), else_=PriceHistory.shop_id),
        },
    )
    async with AsyncSession(engine) as session:
        await session.execute(stmt)
        await session.commit()
    return len(rows)


# --- Regra de queda real ---------------------------------------------------

class PromoResult(NamedTuple):
    is_real: bool
    ref: float | None  # mediana de referência (None se não houve base para calcular)
    n: int  # observações na janela, antes de hoje
    is_lowest: bool  # preço atual <= mínimo da janela (só com base suficiente)
    drop_pct: float | None
    # preço atual < percentil REAL_PROMO_MAX_PERCENTILE da janela (piso anti "preço habitual")
    percentile_ok: bool = False
    percentile_value: float | None = None
    # dias cobertos pelo histórico (da observação mais antiga da janela até hoje):
    # é o N honesto de "menor preço dos últimos N dias".
    covered_days: int = 0


def percentile(values: Iterable[float], pct: float) -> float:
    """Percentil com interpolação linear (mesmo método do numpy padrão / Excel PERCENTIL.INC)."""
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("percentil de lista vazia")
    if not 0 <= pct <= 100:
        raise ValueError("pct deve estar entre 0 e 100")
    pos = (len(data) - 1) * pct / 100.0
    low = int(pos)
    high = min(low + 1, len(data) - 1)
    return data[low] + (data[high] - data[low]) * (pos - low)


def _median(values: list[float]) -> float:
    values = sorted(values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2.0


def evaluate(
    price_now: float,
    observations: Iterable[tuple[str, float]],
    *,
    today: str,
    min_points: int | None = None,
    min_days: int | None = None,
    window_days: int | None = None,
    exclude_recent_days: int | None = None,
    min_drop_pct: float | None = None,
) -> PromoResult:
    """Avalia ``price_now`` contra observações anteriores [(dia AAAA-MM-DD, preço)].

    Só é queda real se:
      * houver >= PRICE_HISTORY_MIN_POINTS observações na janela de
        PRICE_HISTORY_WINDOW_DAYS dias (antes de hoje), cobrindo pelo menos
        PRICE_HISTORY_MIN_DAYS dias (da mais antiga até hoje);
      * a referência for a mediana dessas observações EXCLUINDO hoje e os
        últimos PRICE_REF_EXCLUDE_RECENT_DAYS dias (alta de preço logo antes da
        "promoção" não conta);
      * a referência tiver pelo menos PRICE_REF_MIN_BASIS_POINTS observações
        (fora dos dias recentes), para não se apoiar em 1 ou 2 pontos;
      * a queda for >= REAL_PROMO_MIN_DROP_PCT;
      * o preço atual for MENOR (estrito) que o percentil
        REAL_PROMO_MAX_PERCENTILE de TODAS as observações da janela (inclusive
        as recentes). Sem isso, um produto que alterna R$ 80/120 (mediana 100)
        "cairia 15%" a R$ 85, que é só o preço habitual dele.
    """
    min_points = settings.price_history_min_points if min_points is None else min_points
    min_days = settings.price_history_min_days if min_days is None else min_days
    window_days = settings.price_history_window_days if window_days is None else window_days
    exclude = settings.price_ref_exclude_recent_days if exclude_recent_days is None else exclude_recent_days
    min_drop = settings.real_promo_min_drop_pct if min_drop_pct is None else min_drop_pct

    today_d = date.fromisoformat(today)
    start = today_d - timedelta(days=window_days)
    window = [(date.fromisoformat(d), float(p)) for d, p in observations
              if p is not None and start <= date.fromisoformat(d) < today_d]
    n = len(window)
    if n == 0:
        return PromoResult(False, None, 0, False, None)
    prices = [p for _, p in window]
    floor = percentile(prices, settings.real_promo_max_percentile)
    percentile_ok = price_now < floor

    covered = (today_d - min(d for d, _ in window)).days
    enough = n >= min_points and covered >= min_days
    is_lowest = enough and price_now <= min(p for _, p in window)
    ref_cutoff = today_d - timedelta(days=exclude)
    ref_basis = [p for d, p in window if d < ref_cutoff]
    if not ref_basis:
        return PromoResult(False, None, n, is_lowest, None, percentile_ok, floor, covered)
    ref = _median(ref_basis)
    if ref <= 0:
        return PromoResult(False, None, n, is_lowest, None, percentile_ok, floor, covered)
    drop = (ref - price_now) / ref * 100.0
    is_real = (
        enough
        and len(ref_basis) >= settings.price_ref_min_basis_points
        and drop >= min_drop
        and percentile_ok
    )
    return PromoResult(is_real, ref, n, is_lowest, drop, percentile_ok, floor, covered)


def is_real_promotion(
    price_now: float, observations: Iterable[tuple[str, float]], *, today: str
) -> tuple[bool, float | None, int]:
    """(é queda real, preço de referência, nº de observações)."""
    res = evaluate(price_now, observations, today=today)
    return res.is_real, res.ref, res.n


async def get_observations(
    source: str, item_id: str, *, today: str | None = None, window_days: int | None = None
) -> list[tuple[str, float]]:
    """Observações (dia, preço) da janela, ANTES de hoje."""
    today = today or local_day()
    window_days = settings.price_history_window_days if window_days is None else window_days
    start = (date.fromisoformat(today) - timedelta(days=window_days)).isoformat()
    async with AsyncSession(engine) as session:
        rows = (await session.execute(
            select(PriceHistory.day, PriceHistory.price).where(
                PriceHistory.source == source,
                PriceHistory.product_id == item_id,
                PriceHistory.day >= start,
                PriceHistory.day < today,
            )
        )).all()
    return [(d, float(p)) for d, p in rows]


async def delete_older_than(days: int, now: datetime | None = None) -> int:
    """Retenção: apaga observações com mais de ``days`` dias."""
    from sqlalchemy import delete

    cutoff = (date.fromisoformat(local_day(now)) - timedelta(days=days)).isoformat()
    async with AsyncSession(engine) as session:
        result = await session.execute(delete(PriceHistory).where(PriceHistory.day < cutoff))
        await session.commit()
    return result.rowcount or 0
