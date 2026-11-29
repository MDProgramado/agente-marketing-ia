"""Interface comum dos marketplaces de afiliado."""
from __future__ import annotations

from abc import ABC, abstractmethod

from models.offer import Offer


class MarketplaceError(RuntimeError):
    """Erro de um marketplace (API recusou, fora do ar, link negado...)."""

    def __init__(self, message: str, code: str | int | None = None) -> None:
        super().__init__(message)
        self.code = code


class MarketplaceAdapter(ABC):
    """O que o agente precisa de qualquer marketplace.

    Regras para quem implementa:
      * ``make_affiliate_link`` só devolve link gerado pela API OFICIAL de
        afiliados; se a API recusar, levanta ``MarketplaceError`` (o produto
        não é postado). Nunca devolve URL crua de produto.
      * ``price_ref_type`` precisa refletir a origem real do preço de
        referência (ver ``models.offer``); na dúvida, ``"none"``.
      * ``deal_kind="flash"`` só quando a própria API identifica a oferta
        como relâmpago, com fim explícito. Nada de inferir por desconto.
    """

    #: Valor de ``Offer.source`` produzido por este adapter.
    source: str = ""
    #: True se a API identifica ofertas relâmpago (ver ``search_flash_offers``).
    supports_flash: bool = False

    @abstractmethod
    async def search_offers(self, keyword: str, limit: int = 20) -> list[Offer]:
        """Busca ofertas por palavra-chave. Ofertas inválidas são descartadas."""

    @abstractmethod
    async def get_offer(self, item_id: str, shop_id: str | None = None) -> Offer:
        """Oferta atual de um item específico."""

    @abstractmethod
    async def make_affiliate_link(self, offer: Offer, sub_ids: list[str]) -> str:
        """Link curto de afiliado pela API oficial, com sub_ids de rastreio."""

    async def get_offers_by_ids(self, ids: list[str]) -> list[Offer]:
        """Preço atual de vários itens por id (watchlist diária). Opcional.

        Padrão: não suportado; a watchlist pula a fonte. Itens que a API não
        devolver ficam de fora da lista (sem erro).
        """
        raise NotImplementedError(f"{type(self).__name__} não consulta itens por id")

    async def search_flash_offers(self, limit: int = 20) -> list[Offer]:
        """Ofertas relâmpago identificadas pela API. Padrão: não suportado."""
        raise NotImplementedError(f"{type(self).__name__} não identifica ofertas relâmpago")

    async def aclose(self) -> None:  # noqa: B027 - opcional para quem não tem recursos
        """Libera recursos (clientes HTTP)."""
