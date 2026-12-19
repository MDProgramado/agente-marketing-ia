"""Preço atual de uma oferta guardada (busca sob demanda e estoque), antes de publicar."""
from __future__ import annotations

from collections.abc import Mapping

from loguru import logger

from models.offer import Offer
from services.marketplaces.base import MarketplaceAdapter


async def current_offer(adapters: Mapping[str, MarketplaceAdapter], offer: Offer) -> tuple[Offer | None, str]:
    """A oferta com o preço de agora, ou (None, motivo) para não publicar.

    Na Shopee o item é consultado de novo; se o preço subiu, não publica. O ML
    não consulta item por id: fica o preço guardado, com aviso.
    """
    adapter = adapters.get(offer.source)
    if offer.source != "shopee" or not offer.shop_id or adapter is None:
        return offer, "preço da busca, não reconferido"
    try:
        fresh = await adapter.get_offer(offer.item_id, offer.shop_id)
    except Exception as exc:  # noqa: BLE001 - sem conferir, não publica
        logger.warning(f"Não conferi o preço de {offer.item_id}: {type(exc).__name__}")
        return None, f"não consegui conferir o preço atual ({type(exc).__name__}); tente de novo"
    if fresh.price_now is None or (offer.price_now is not None and fresh.price_now > offer.price_now + 0.005):
        was = f"R$ {offer.price_now:.2f}" if offer.price_now is not None else "?"
        now_ = f"R$ {fresh.price_now:.2f}" if fresh.price_now is not None else "sem preço"
        return None, f"o preço mudou de {was} para {now_}; busque de novo"
    return fresh, "preço conferido agora"
