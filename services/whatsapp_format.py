"""Texto de oferta no formato do WhatsApp (*negrito*, _itálico_, sem HTML).

Mesmas regras da legenda do Telegram (``services.caption``):
  * preço, desconto, cupom e link vêm do ``Offer`` (dados do marketplace e do
    banco), nunca do LLM. A copy do LLM passa por ``sanitize_copy`` (remove
    URLs, R$, %, cupom e "promoção" sem queda real);
  * preço antigo riscado (~R$ X~) → preço novo só com histórico próprio
    (own_history), com a nota do preço médio; nunca o "preço original" do
    marketplace;
  * oferta com cupom vencido não é formatada (``ExpiredCouponError``).

Título e copy têm os marcadores do WhatsApp (* _ ~ `) e sinais < > removidos,
para não quebrar a formatação nem sobrar nada parecido com HTML.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from models.offer import Offer
from services.caption import (
    NAME_MAX_CHARS,
    SOURCE_LABELS,
    ExpiredCouponError,
    _format_local,
    format_brl,
    lowest_note,
    reference_note,
    sanitize_copy,
)

_UNSAFE = re.compile(r"[*_~`<>]")


def clean_text(text: str) -> str:
    """Remove marcadores do WhatsApp e < > (evita formatação quebrada e HTML)."""
    return re.sub(r"\s{2,}", " ", _UNSAFE.sub("", text or "")).strip()


def format_offer_whatsapp(offer: Offer, copy: str, link: str, *, now: datetime | None = None) -> str:
    """Bloco de uma oferta para o WhatsApp, com o link curto no fim."""
    now = now or datetime.now(UTC)
    if offer.has_coupon and not offer.coupon_is_valid(now):
        raise ExpiredCouponError(f"cupom {offer.coupon_code} sem validade futura")

    is_promo = offer.price_ref_type == "own_history"
    lines = [f"*{clean_text(offer.title)[:NAME_MAX_CHARS]}*"]
    clean = clean_text(sanitize_copy(copy, is_promo))
    if clean:
        lines.append(f"_{clean}_")
    if is_promo:
        lines.append("🔻 *PROMOÇÃO*: preço abaixo do habitual")
    if offer.price_now is not None:
        if offer.shows_from_to:
            lines.append(
                f"💰 ~{format_brl(float(offer.price_ref))}~ → *{format_brl(float(offer.price_now))}* "
                f"_({reference_note(offer.price_ref_days)})_"
            )
        else:
            lines.append(f"💰 *{format_brl(float(offer.price_now))}*")
    if offer.discount_pct and offer.price_ref_type != "list":
        label = SOURCE_LABELS.get(offer.source, f"em {offer.source}")
        lines.append(f"🏷️ {int(round(offer.discount_pct))}% de desconto {label}")
    if offer.coupon_code:
        coupon = f"🎟️ Cupom: *{clean_text(offer.coupon_code)}*"
        if offer.coupon_min_value:
            coupon += f" (compras a partir de {format_brl(float(offer.coupon_min_value))})"
        lines.append(coupon)
        lines.append(f"⏳ Cupom válido até {_format_local(offer.coupon_valid_until)}")
    if offer.price_is_lowest:
        lines.append(f"📉 {lowest_note(offer.price_ref_days)}")
    if offer.rating:
        lines.append(f"⭐ {offer.rating:.1f}/5")
    lines.append(f"👉 {link}")
    return "\n".join(lines)


LINE_TITLE_CHARS = 60


def format_offer_line(offer: Offer, link: str, *, now: datetime | None = None) -> str:
    """Linha curta da oferta num lote do grupo: título, preço, desconto, cupom e o link curto."""
    now = now or datetime.now(UTC)
    if offer.has_coupon and not offer.coupon_is_valid(now):
        raise ExpiredCouponError(f"cupom {offer.coupon_code} sem validade futura")
    title = clean_text(offer.title)
    if len(title) > LINE_TITLE_CHARS:
        title = title[:LINE_TITLE_CHARS - 1].rstrip() + "…"
    parts = [f"*{title}*"]
    if offer.price_now is not None:
        parts.append(format_brl(float(offer.price_now)))
    if offer.discount_pct and offer.price_ref_type != "list":
        parts.append(f"{int(round(offer.discount_pct))}% off")
    if offer.coupon_code:
        parts.append(f"cupom {clean_text(offer.coupon_code)}")
    head = ("🔻 " if offer.price_ref_type == "own_history" else "") + " · ".join(parts)
    return f"{head}\n👉 {link}"


def day_period(now: datetime, tz: str) -> str:
    hour = now.astimezone(ZoneInfo(tz)).hour
    return "manhã" if hour < 12 else "tarde" if hour < 18 else "noite"


def build_group_batch(label: str, period: str, footer: str, lines: list[str]) -> str:
    """Mensagem de lote no grupo: título com o nome do grupo e o período, as ofertas e o rodapé."""
    return build_digest(f"🔥 *{clean_text(label)}* — ofertas da {period}", footer, lines)


def build_digest(title: str, footer: str, items: list[str]) -> str:
    """Lote: título fixo, ofertas numeradas e rodapé fixo."""
    parts = [title.strip(), ""]
    for i, item in enumerate(items, 1):
        parts.append(f"{i}️⃣ {item}" if i <= 9 else f"{i}. {item}")
        parts.append("")
    parts.append(footer.strip())
    return "\n".join(parts)
