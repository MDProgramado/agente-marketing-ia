"""Adapter da Shopee: ``ShopeeService`` (cliente GraphQL) → ``Offer``.

Mapeamento de preço (confirmado no schema real do productOfferV2):
  * ``price``              → ``price_now``
  * ``priceDiscountRate``  → ``discount_pct``; é o desconto declarado pelo
    vendedor sobre o "preço original" dele, por isso ``price_ref_type`` é
    ``seller_discount`` (a legenda NÃO mostra "de R$ X por R$ Y" para ele).
  * não há "preço anterior" nem "menor preço" na API, então ``price_ref`` fica
    vazio; a referência confiável vem do nosso histórico (``own_history``),
    aplicada pelo agente quando a regra de queda real é satisfeita.

Relâmpago: NÃO suportado. Introspecção autenticada (2026-11-28) do schema
inteiro: productOfferV2 (argumentos listType, matchId, keyword, sortType, page,
limit, itemId, shopId, productCatId, isAMSOffer, isKeySeller), shopeeOfferV2
(offerType: em todas as campanhas reais = 2, categorias) e shopOfferV2 não têm
argumento nem campo de oferta relâmpago. ``periodStartTime``/``periodEndTime``
são o período da comissão (vêm até 2999-12-31) e vão para
``Offer.commission_ends_at``, nunca para ``deal_ends_at``. Por isso
``supports_flash = False`` e não há heurística por desconto.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from config.settings import settings
from models.offer import Offer
from services.marketplaces.base import MarketplaceAdapter, MarketplaceError
from services.shopee import OPEN_ENDED_PERIOD_YEAR, ShopeeService


def _period_end(value: Any) -> datetime | None:
    """periodEndTime (unix) → datetime; o "2999-12-31" da Shopee vira None (sem fim)."""
    if not value:
        return None
    try:
        dt = datetime.fromtimestamp(int(value), UTC)
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    return None if dt.year >= OPEN_ENDED_PERIOD_YEAR else dt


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
        commission_ends_at=_period_end(node.get("periodEndTime")),
    )


# Pausa entre consultas por item da watchlist (a API tem rate limit).
WATCHLIST_REQUEST_INTERVAL = settings.watchlist_request_interval_seconds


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
        # O desconto mínimo (SHOPEE_MIN_DISCOUNT_PCT) é aplicado pelo agente, depois
        # de gravar o histórico de preço de todos os resultados.
        return self._to_offers(await self.service.search_products(keyword, limit=limit))

    async def get_offer(self, item_id: str, shop_id: str | None = None) -> Offer:
        if shop_id is None:
            raise ValueError("a Shopee precisa de shop_id para consultar um item")
        return offer_from_shopee(await self.service.product_offer(shop_id, item_id))

    async def get_offers_by_ids(self, ids: list[str]) -> list[Offer]:
        """Watchlist: uma consulta productOfferV2(itemId) por item (a API não aceita lista).

        Cada item é isolado: id inválido ou erro da API num item é registrado e
        pulado. Só se TODOS os itens falharem o erro sobe (conta no alerta de
        saúde e o lote é tentado de novo).
        """
        valid = [i for i in ids if str(i).isdigit()]  # itemId da Shopee é numérico
        for bad in set(ids) - set(valid):
            logger.warning(f"Watchlist: id da Shopee inválido ignorado: {bad!r}")
        offers: list[Offer] = []
        failures: list[MarketplaceError] = []
        for i, item_id in enumerate(valid):
            if i and WATCHLIST_REQUEST_INTERVAL:
                await asyncio.sleep(WATCHLIST_REQUEST_INTERVAL)
            try:
                node = await self.service.offer_by_item_id(item_id)
            except MarketplaceError as exc:
                logger.warning(f"Watchlist: item {item_id} falhou: {exc}")
                failures.append(exc)
                continue
            if node is None:
                continue
            try:
                offers.append(offer_from_shopee(node))
            except (ValueError, TypeError) as exc:
                logger.warning(f"Watchlist: oferta {item_id} ignorada (dados inválidos): {exc}")
        if valid and len(failures) == len(valid):
            raise failures[-1]
        return offers

    async def make_affiliate_link(self, offer: Offer, sub_ids: list[str]) -> str:
        # generate_short_link valida o host, remove tracking de terceiros e
        # levanta ShopeeAPIError (MarketplaceError) se a Shopee recusar.
        return await self.service.generate_short_link(offer.link_product or "", sub_ids)

    async def aclose(self) -> None:
        await self.service.aclose()
