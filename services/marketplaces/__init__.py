"""Adapters de marketplaces de afiliado (Shopee hoje; Mercado Livre e Amazon depois)."""
from services.marketplaces.base import MarketplaceAdapter, MarketplaceError

__all__ = ["MarketplaceAdapter", "MarketplaceError"]
