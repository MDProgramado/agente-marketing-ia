"""Oferta normalizada, independente do marketplace (Shopee, Mercado Livre, Amazon).

Cada adapter (``services/marketplaces``) converte o formato da sua API para
``Offer``. Daqui para frente o pipeline (score, legenda, agendamento) só vê
``Offer``.

``price_ref`` / ``price_ref_type`` dizem DE ONDE vem o "preço de referência":

* ``own_history``  mediana do nosso ``price_history`` (regra de queda real);
* ``was``          preço anterior informado pelo marketplace ("antes era");
* ``lowest``       menor preço recente informado pelo marketplace;
* ``list``         preço de lista/tabela (do fabricante, costuma ser inflado);
* ``seller_discount`` desconto declarado pelo próprio vendedor;
* ``informado_pelo_admin`` preço riscado digitado no /ml (só registro);
* ``none``         sem referência.

Só ``own_history`` vira "de" na legenda (ver ``SHOWS_FROM_TO``): ele só é
aplicado quando a regra de queda real (services/price_history.evaluate) passa.
O "preço original"/"antes era" informado pelo marketplace (was, lowest, list,
seller_discount) nunca é mostrado como "de".
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

SOURCES = ("shopee", "mercadolivre", "amazon")
PRICE_REF_TYPES = ("own_history", "was", "lowest", "list", "seller_discount", "informado_pelo_admin", "none")
SHOWS_FROM_TO = frozenset({"own_history"})
DEAL_KINDS = ("regular", "flash")


def _aware(dt: datetime | None, name: str) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        raise ValueError(f"{name} precisa ter fuso horário (use UTC)")
    return dt


@dataclass
class Offer:
    source: str
    item_id: str
    title: str
    image: str | None
    link_product: str | None
    price_now: float | None
    price_ref: float | None = None
    price_ref_type: str = "none"
    discount_pct: float | None = None
    coupon_code: str | None = None
    coupon_min_value: float | None = None
    coupon_valid_until: datetime | None = None
    # Cupom do canal oficial de afiliados do ML (ml_coupon): tipo ("pct" |
    # "fixed"), valor e teto. Com eles a legenda mostra o preço ESTIMADO com
    # o cupom ("~R$ ..."); sem eles, o bloco de cupom antigo (cupom do admin).
    coupon_kind: str | None = None
    coupon_value: float | None = None
    coupon_max_discount: float | None = None
    deal_ends_at: datetime | None = None
    deal_kind: str = "regular"
    # Dados extras do marketplace (score, dedup, exibição). Não obrigatórios.
    shop_id: str | None = None
    rating: float | None = None
    sales: int | None = None
    commission: float | None = None
    offer_link: str | None = None
    # Fim do período da comissão de afiliado (não é fim de promoção!).
    commission_ends_at: datetime | None = None
    # Preenchidos pela regra de queda real (services/price_history.evaluate).
    price_is_lowest: bool = False
    price_ref_points: int | None = None
    # Dias cobertos pelo histórico próprio (N das notas "últimos N dias").
    price_ref_days: int | None = None

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source inválido: {self.source!r}; use {SOURCES}")
        if self.price_ref_type not in PRICE_REF_TYPES:
            raise ValueError(f"price_ref_type inválido: {self.price_ref_type!r}; use {PRICE_REF_TYPES}")
        if self.deal_kind not in DEAL_KINDS:
            raise ValueError(f"deal_kind inválido: {self.deal_kind!r}; use {DEAL_KINDS}")
        if not self.item_id:
            raise ValueError("item_id é obrigatório")
        if self.rating is not None and not 0 <= self.rating <= 5:
            raise ValueError(f"rating fora de 0-5: {self.rating}")
        if self.price_now is not None and self.price_now < 0:
            raise ValueError("price_now negativo")
        if self.deal_kind == "flash" and self.deal_ends_at is None:
            raise ValueError("oferta relâmpago precisa de deal_ends_at")
        _aware(self.coupon_valid_until, "coupon_valid_until")
        if self.coupon_kind is not None and self.coupon_kind not in ("pct", "fixed"):
            raise ValueError(f"coupon_kind inválido: {self.coupon_kind!r}")
        _aware(self.deal_ends_at, "deal_ends_at")
        _aware(self.commission_ends_at, "commission_ends_at")

    @property
    def shows_from_to(self) -> bool:
        """True se a legenda pode mostrar o preço antigo riscado (só histórico próprio)."""
        return (
            self.price_ref_type in SHOWS_FROM_TO
            and self.price_ref is not None
            and self.price_now is not None
            and self.price_ref > self.price_now
        )

    @property
    def has_coupon(self) -> bool:
        return bool(self.coupon_code)

    def coupon_is_valid(self, now: datetime | None = None) -> bool:
        """Cupom só vale com validade explícita e ainda no futuro."""
        if not self.coupon_code or self.coupon_valid_until is None:
            return False
        return self.coupon_valid_until > (now or datetime.now(UTC))
