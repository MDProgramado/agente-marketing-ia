"""Adapter da Shopee: ``ShopeeService`` (cliente GraphQL) → ``Offer``.

Mapeamento de preço (confirmado no schema real do productOfferV2):
  * ``price``              → ``price_now``
  * ``priceDiscountRate``  → ``discount_pct``; é o desconto declarado pelo
    vendedor sobre o "preço original" dele, por isso ``price_ref_type`` é
    ``seller_discount`` (a legenda NÃO mostra "de R$ X por R$ Y" para ele).
  * não há "preço anterior" nem "menor preço" na API, então ``price_ref`` fica
    vazio; a referência confiável vem do nosso histórico (``own_history``),
    aplicada pelo agente quando a regra de queda real é satisfeita.

Relâmpago: o productOfferV2 não tem argumento nem campo que identifique oferta
relâmpago (ver docs no ``search_flash_offers`` da classe base), então
``supports_flash`` é False.
"""
from __future__ import annotations

from typing import Any

from loguru import logger

from models.offer import Offer
from services.marketplaces.base import MarketplaceAdapter
from services.shopee import ShopeeService


def offer_from_shopee(node: dict[str, Any]) -> Offer:
    """Nó normalizado de ``ShopeeService`` (``normalize_offer``) → ``Offer``."""
    discount = node.get("discount")
    return Offer(
        source="shopee",
        item_id=str(node.get("itemId") or ""),
        title=node.get("productName") or "Produto sem nome",
        image=node.get("imageUrl") or None,
        link_product=node.get("productLink") or None,
        price_now=node.get("price"),
        price_ref=None,
        price_ref_type="seller_discount" if discount else "none",
        discount_pct=float(discount) if discount is not None else None,
        shop_id=str(node["shopId"]) if node.get("shopId") is not None else None,
        rating=node.get("ratingStar"),
        sales=node.get("sales"),
        commission=node.get("commission"),
        offer_link=node.get("offerLink") or None,
    )


class ShopeeAdapter(MarketplaceAdapter):
    source = "shopee"
    supports_flash = False

    def __init__(self, service: ShopeeService):
        self.service = service

    def _to_offers(self, nodes: list[dict[str, Any]]) -> list[Offer]:
        offers: list[Offer] = []
        for node in nodes:
            try:
                offers.append(offer_from_shopee(node))
            except (ValueError, TypeError) as exc:
                logger.warning(f"Oferta da Shopee ignorada (dados inválidos): {exc}")
        return offers

    async def search_offers(self, keyword: str, limit: int = 20) -> list[Offer]:
        return self._to_offers(await self.service.search_products(keyword, limit=limit))

    async def get_offer(self, item_id: str, shop_id: str | None = None) -> Offer:
        if shop_id is None:
            raise ValueError("a Shopee precisa de shop_id para consultar um item")
        return offer_from_shopee(await self.service.product_offer(shop_id, item_id))

    async def make_affiliate_link(self, offer: Offer, sub_ids: list[str]) -> str:
        # generate_short_link valida o host, remove tracking de terceiros e
        # levanta ShopeeAPIError (MarketplaceError) se a Shopee recusar.
        return await self.service.generate_short_link(offer.link_product or "", sub_ids)

    async def aclose(self) -> None:
        await self.service.aclose()
