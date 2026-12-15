"""Adapter do Mercado Livre automático: cliente HTTP do ``ml_service``.

O ML não tem API de afiliado. O ``ml_service`` (outro processo, na VPS, ver
docs/ML_SERVICE.md) usa um Chrome logado via CDP para buscar ofertas e gerar
o link meli.la pela Barra de Afiliados. Este adapter só conversa com ele por
HTTP com ``Authorization: Bearer``; o agente não ganha nenhuma dependência.

Mapeamento (campos do ``ml_service`` → ``Offer``):
  * ``preco``           → ``price_now``
  * ``preco_anterior``  → ``price_ref`` com ``price_ref_type="was"``, só quando
    é maior que o preço atual ("antes era" do ML; nunca vira "de" na legenda);
  * ``desconto``/``nota``/``vendas``/``imagem`` → ``discount_pct``/``rating``/
    ``sales``/``image``. Oferta sem imagem ou com dados inválidos é descartada.

Link de afiliado, nesta ordem:
  1. ``link_product`` que já é link de afiliado válido (oferta vinda do /ml):
     usado como está, sem chamar o serviço;
  2. cache por ``item_id`` (``cache_hours``): o mesmo anúncio não gasta outro
     link do limite horário do serviço;
  3. ``POST /link``; a resposta passa de novo por ``validate_link``.
``sub_ids`` são ignorados: a Barra de Afiliados não tem parâmetro de rastreio.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

import httpx
from loguru import logger

from models.offer import Offer
from services.marketplaces.base import MarketplaceAdapter, MarketplaceError
from services.marketplaces.manual import ManualEntryError, validate_link

SOURCE = "mercadolivre"
# /link pode esperar o intervalo mínimo, abrir o anúncio e aguardar o botão.
DEFAULT_TIMEOUT_SECONDS = 90.0
MAX_LIMIT = 100
_CODE_RE = re.compile(r"^[a-z_]{1,40}$")


def offer_from_ml(item: dict[str, Any]) -> Offer:
    """Item de ``GET /ofertas`` → ``Offer``. ValueError/TypeError se inválido."""
    image = item.get("imagem")
    if not isinstance(image, str) or not image.startswith("https://"):
        raise ValueError("oferta sem imagem")
    url = item.get("url")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError("oferta sem url https")
    price = _number(item.get("preco"), "preco")
    if price is None or price <= 0:
        raise ValueError("oferta sem preço")
    previous = _number(item.get("preco_anterior"), "preco_anterior")
    has_was = previous is not None and previous > price
    title = item.get("titulo")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("oferta sem título")
    sales = item.get("vendas")
    if sales is not None and (isinstance(sales, bool) or not isinstance(sales, int)):
        raise ValueError("vendas inválido")
    return Offer(
        source=SOURCE,
        item_id=str(item.get("item_id") or ""),
        title=title.strip(),
        image=image,
        link_product=url,
        price_now=price,
        price_ref=previous if has_was else None,
        price_ref_type="was" if has_was else "none",
        discount_pct=_number(item.get("desconto"), "desconto"),
        rating=_number(item.get("nota"), "nota"),
        sales=sales,
    )


def _number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} inválido")
    return float(value)


class MercadoLivreAdapter(MarketplaceAdapter):
    source = SOURCE
    supports_flash = False

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        cache_hours: float = 24,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            transport=transport,
        )
        self._cache_seconds = max(0.0, float(cache_hours)) * 3600
        self._clock = clock
        self._links: dict[str, tuple[str, float]] = {}

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            # Só o tipo da falha: a mensagem do httpx pode trazer a URL inteira.
            raise MarketplaceError(
                f"ml_service: servico_inacessivel ({type(exc).__name__})", code="servico_inacessivel"
            ) from None
        if response.status_code != 200:
            code = _error_code(response)
            raise MarketplaceError(f"ml_service: {code} (HTTP {response.status_code})", code=code)
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise MarketplaceError("ml_service: resposta_invalida (HTTP 200)", code="resposta_invalida")
        return data

    async def search_offers(self, keyword: str, limit: int = 20) -> list[Offer]:
        params = {"termo": keyword, "limite": max(1, min(int(limit), MAX_LIMIT))}
        return self._offers(await self._request("GET", "/ofertas", params=params))

    async def search_category(self, category_id: str, limit: int = 20) -> list[Offer]:
        """Ofertas de uma categoria do ML (id MLB...), só as enviadas pelo Full."""
        params = {"categoria": category_id, "full": "true", "limite": max(1, min(int(limit), MAX_LIMIT))}
        return self._offers(await self._request("GET", "/ofertas", params=params))

    async def list_offers(self, url: str, limit: int = 40) -> list[Offer]:
        """Produtos de uma lista do ML (ex.: o bit.ly de um cupom): cliente do ``GET /lista``."""
        params = {"url": url, "limite": max(1, min(int(limit), MAX_LIMIT))}
        return self._offers(await self._request("GET", "/lista", params=params))

    def _offers(self, data: dict[str, Any]) -> list[Offer]:
        items = data.get("ofertas")
        if not isinstance(items, list):
            raise MarketplaceError("ml_service: resposta_invalida (HTTP 200)", code="resposta_invalida")
        offers: list[Offer] = []
        for item in items:
            try:
                if not isinstance(item, dict):
                    raise TypeError("item não é objeto")
                offers.append(offer_from_ml(item))
            except (ValueError, TypeError) as exc:
                logger.warning(f"Oferta do Mercado Livre ignorada (dados inválidos): {exc}")
        return offers

    async def get_offer(self, item_id: str, shop_id: str | None = None) -> Offer:
        raise NotImplementedError("ml_service não consulta item por id")

    def _known_link(self, offer: Offer) -> str | None:
        """Link que dispensa o serviço: já de afiliado (oferta do /ml) ou em cache."""
        try:
            return validate_link(offer.link_product or "")
        except ManualEntryError:
            pass
        cached = self._links.get(offer.item_id)
        if cached and cached[1] > self._clock():
            return cached[0]
        return None

    def needs_service(self, offer: Offer) -> bool:
        """True se ``make_affiliate_link`` vai chamar ``POST /link`` para esta oferta.

        O agente usa isto para só contar sucesso/erro de link (alerta de saúde)
        quando o serviço foi de fato chamado: um link do cache não prova que a
        sessão do Chrome está viva.
        """
        return self._known_link(offer) is None

    def _remember(self, item_id: str, link: str) -> None:
        now = self._clock()
        # Limpa os vencidos a cada inserção: o cache não cresce sem limite.
        for key in [k for k, (_, expires) in self._links.items() if expires <= now]:
            del self._links[key]
        self._links[item_id] = (link, now + self._cache_seconds)

    async def make_affiliate_link(self, offer: Offer, sub_ids: list[str]) -> str:
        known = self._known_link(offer)
        if known is not None:
            return known

        data = await self._request("POST", "/link", json={"url": offer.link_product or ""})
        try:
            link = validate_link(str(data.get("link") or ""))
        except ManualEntryError:
            raise MarketplaceError("ml_service: link_invalido (HTTP 200)", code="link_invalido") from None
        if self._cache_seconds:
            self._remember(offer.item_id, link)
        return link

    async def aclose(self) -> None:
        await self._client.aclose()


def _error_code(response: httpx.Response) -> str:
    try:
        code = response.json().get("erro")
    except (ValueError, AttributeError):
        code = None
    if isinstance(code, str) and _CODE_RE.match(code):
        return code
    return f"http_{response.status_code}"
