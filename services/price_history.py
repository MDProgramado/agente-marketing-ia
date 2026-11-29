"""Histórico de preço próprio: observações diárias e a regra de queda real.

Registro (``record_observations``): para TODO resultado de busca de todo
adapter, antes de qualquer filtro, grava (fonte, item, dia local, preço).
Um registro por item por dia, mantendo o MENOR preço do dia (upsert com índice
único source+product_id+day), tudo numa transação. Dry-run não chama isto.
"""
from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from sqlalchemy import case
from sqlalchemy.ext.asyncio import AsyncSession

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
    offers: Iterable[Offer], niche: str | None = None, now: datetime | None = None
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
            "niche": niche,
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
