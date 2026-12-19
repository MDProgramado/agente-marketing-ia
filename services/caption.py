"""Legenda dos posts.

Divisão de responsabilidades:
  * o LLM gera SÓ uma frase de copy (gancho), sem números e sem links;
  * o código monta a legenda final com nome, preço, desconto e link curto
    vindos da API da Shopee (``build_post_caption``).

A copy do LLM é sanitizada: URLs, valores em R$, percentuais e menções a
cupom são removidos, e as palavras "promoção"/"queda" só podem aparecer quando
a regra de queda real de preço (``services.scoring.is_real_promotion``) foi
satisfeita.

Regras de preço (``build_offer_caption``):
  * preço antigo riscado → preço novo SÓ com ``price_ref_type="own_history"``
    (histórico próprio que passou na regra de queda real), com a nota
    "(preço mediano dos últimos N dias)", N = dias que o histórico cobre; o "preço original" do marketplace
    nunca vira "de"; nos outros casos, só o preço atual;
  * "Menor preço dos últimos N dias" quando ``price_is_lowest``;
  * o percentual de desconto do marketplace aparece para seller_discount (é o
    desconto que a própria Shopee exibe) e nunca para list (preço de lista
    costuma ser inflado).

Cupom: o código vem sempre do banco (``Offer.coupon_code``, preenchido por
``services.coupons`` ou pelo CouponJob a partir de ``ml_coupon``), nunca do
LLM; legenda com cupom vencido não é montada. Cupom do canal oficial do ML
(``Offer.coupon_kind``) mostra o preço ESTIMADO com o cupom, sempre com "~"
(o desconto real só aparece no checkout) e nunca como "de R$ X por R$ Y".
"""
from __future__ import annotations

import html
import re
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from loguru import logger
from openai import AsyncOpenAI

from config.settings import settings
from models.offer import Offer
from models.schemas import ProductOpportunity
from services.ml_coupons import estimated_price

COPY_MAX_CHARS = 280
NAME_MAX_CHARS = 200

_URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(?:com|br|ee|net|io)(?:/\S*)?)", re.I)
_MONEY_RE = re.compile(r"R\$\s*\d[\d.,]*", re.I)
_PCT_RE = re.compile(r"\d+[\d.,]*\s*%")
_COUPON_RE = re.compile(r"\b(cupom|cupons|cupon|coupon|c[oó]digo)\b\s*:?\s*[A-Z0-9_-]*", re.I)
SOURCE_LABELS = {"shopee": "na Shopee", "mercadolivre": "no Mercado Livre", "amazon": "na Amazon"}


class ExpiredCouponError(ValueError):
    """Oferta com cupom cuja validade já passou: o post não pode sair."""


_PROMO_RE = re.compile(
    r"\b(promo[cç][aã]o|promo[cç][oõ]es|promo|queda|baixou|caiu|menor\s+pre[cç]o)\b",
    re.I,
)


def sanitize_copy(text: str, is_promo: bool) -> str:
    """Remove do texto do LLM tudo que só o código pode afirmar."""
    text = _URL_RE.sub("", text or "")
    text = _MONEY_RE.sub("", text)
    text = _PCT_RE.sub("", text)
    text = _COUPON_RE.sub("", text)
    if not is_promo:
        text = _PROMO_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return text.strip()[:COPY_MAX_CHARS]


def format_brl(value: float) -> str:
    """49.9 -> 'R$ 49,90'."""
    whole = f"{value:,.2f}"  # 1,234.56
    return "R$ " + whole.replace(",", "X").replace(".", ",").replace("X", ".")


def offer_from_product(product: ProductOpportunity, is_promo: bool, *, source: str = "shopee") -> Offer:
    """Compatibilidade: ``ProductOpportunity`` (modelo antigo) → ``Offer``."""
    discount = product.discount
    return Offer(
        source=source,
        item_id=product.item_id or "legacy",
        title=product.product_name,
        image=product.image,
        link_product=product.product_link,
        price_now=product.price,
        price_ref_type="own_history" if is_promo else ("seller_discount" if discount else "none"),
        discount_pct=discount,
        rating=product.rating,
        sales=product.sales,
        commission=product.commission,
        shop_id=product.shop_id,
    )


def _days(days: int | None) -> int:
    """N honesto: os dias que o histórico realmente cobre (no máximo a janela)."""
    window = settings.price_history_window_days
    return min(days, window) if days else window


def reference_note(days: int | None = None) -> str:
    # A referência é a MEDIANA (sem os dias mais recentes), não a média.
    return f"preço mediano dos últimos {_days(days)} dias"


def lowest_note(days: int | None = None) -> str:
    return f"Menor preço dos últimos {_days(days)} dias"


def _format_local(dt: datetime) -> str:
    return dt.astimezone(ZoneInfo(settings.timezone)).strftime("%d/%m às %H:%M")


def format_brl_short(value: float) -> str:
    """Valor redondo sem centavos: 500 -> 'R$ 500'; 150.5 -> 'R$ 150,50'."""
    if float(value).is_integer():
        return "R$ " + f"{int(value):,}".replace(",", ".")
    return format_brl(value)


def _format_pct(value: float) -> str:
    return f"{int(value)}" if float(value).is_integer() else f"{value:g}".replace(".", ",")


def ml_coupon_lines(offer: Offer, now: datetime) -> list[str]:
    """Bloco do cupom do canal oficial do ML: preço estimado com "~" e validade."""
    code = f"<code>{html.escape(offer.coupon_code or '')}</code>"
    if offer.coupon_kind == "pct":
        detail = f"{_format_pct(float(offer.coupon_value))}% OFF"
        if offer.coupon_max_discount is not None:
            detail += f", máx. {format_brl_short(float(offer.coupon_max_discount))}"
    else:
        detail = f"{format_brl_short(float(offer.coupon_value))} OFF"
    if offer.price_now is not None:
        estimate = estimated_price(offer.price_now, offer.coupon_kind, offer.coupon_value, offer.coupon_max_discount)
        line = f"🎟 Com o cupom {code}: ~{format_brl(float(estimate))} ({detail})"
    else:
        line = f"🎟 Cupom {code} ({detail})"
    tz = ZoneInfo(settings.timezone)
    until = offer.coupon_valid_until.astimezone(tz)
    when = "só hoje" if until.date() == now.astimezone(tz).date() else f"até {until:%d/%m}"
    return [line, f"⏳ Válido {when}, enquanto durarem os estoques"]


def build_offer_caption(offer: Offer, copy: str, link: str, *, now: datetime | None = None) -> str:
    """Monta a legenda HTML final do post (limite do Telegram: 1024).

    Levanta ``ExpiredCouponError`` se a oferta tem cupom e ele não está válido.
    """
    now = now or datetime.now(UTC)
    if offer.has_coupon and not offer.coupon_is_valid(now):
        raise ExpiredCouponError(f"cupom {offer.coupon_code} sem validade futura")

    is_promo = offer.price_ref_type == "own_history"
    # Orçamentos fixos (nome 200 + copy 280 + linhas fixas/link) cabem em 1024
    # mesmo após html.escape, sem nunca cortar preço ou link.
    name = offer.title[:NAME_MAX_CHARS]
    lines = [f"<b>{html.escape(name)}</b>"]
    clean = sanitize_copy(copy, is_promo)
    if clean:
        lines.append(html.escape(clean))
    lines.append("")
    if is_promo:
        lines.append("🔻 <b>PROMOÇÃO</b>: preço abaixo do habitual")
    if offer.price_now is not None:
        if offer.shows_from_to:
            lines.append(
                f"💰 <s>{format_brl(float(offer.price_ref))}</s> → <b>{format_brl(float(offer.price_now))}</b> "
                f"<i>({reference_note(offer.price_ref_days)})</i>"
            )
        else:
            lines.append(f"💰 {format_brl(float(offer.price_now))}")
    if offer.discount_pct and offer.price_ref_type != "list":
        label = SOURCE_LABELS.get(offer.source, f"em {offer.source}")
        lines.append(f"🏷️ {int(round(offer.discount_pct))}% de desconto {label}")
    if offer.coupon_code and offer.coupon_kind:
        lines.extend(ml_coupon_lines(offer, now))
    elif offer.coupon_code:
        coupon = f"🎟️ Cupom: <code>{html.escape(offer.coupon_code)}</code>"
        if offer.coupon_min_value:
            coupon += f" (compras a partir de {format_brl(float(offer.coupon_min_value))})"
        lines.append(coupon)
        lines.append(f"⏳ Cupom válido até {_format_local(offer.coupon_valid_until)}")
    if offer.price_is_lowest:
        lines.append(f"📉 {lowest_note(offer.price_ref_days)}")
    if offer.rating:
        lines.append(f"⭐ {offer.rating:.1f}/5")
    lines.append("")
    lines.append(f"👉 {html.escape(link)}")
    return "\n".join(lines)


def build_post_caption(
    product: ProductOpportunity, copy: str, link: str, is_promo: bool
) -> str:
    """Compatibilidade com o modelo antigo; delega para ``build_offer_caption``."""
    return build_offer_caption(offer_from_product(product, is_promo), copy, link)


class CaptionService:
    """Gera a frase de copy via LLM (único uso do LLM no pipeline)."""

    def __init__(self, openai_client: AsyncOpenAI, model: str = "openai/gpt-4o-mini"):
        self.client = openai_client
        self.model = model

    async def generate(self, product: ProductOpportunity | Offer, tone: str = "entusiasmado") -> str:
        """Retorna uma frase curta de copy. Fallback fixo se o LLM falhar.

        O LLM recebe só o nome do produto: nunca preço, desconto, link ou cupom.
        Com LEGENDA_MODO=template, não chama o LLM: a copy fica vazia e a
        legenda sai só com os dados da oferta (título, preço, desconto, nota e link).
        """
        if settings.legenda_modo == "template":
            return ""
        name = product.title if isinstance(product, Offer) else product.product_name
        source = product.source if isinstance(product, Offer) else "shopee"
        prompt = (
            f"Produto: {name}\n\n"
            "Escreva UMA frase curta (até 160 caracteres) em português para "
            "divulgar este produto num canal de ofertas do Telegram. Use 1 ou 2 "
            "emojis. NÃO cite preço, valores, percentuais, links, cupons, nem as palavras "
            f"'promoção' ou 'queda'. Tom: {tone}. Responda só com a frase."
        )
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "Você é um redator de marketing conciso para redes sociais.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=100,
            )
            text = (response.choices[0].message.content or "").strip()
            return text or self._fallback_copy(source)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Falha ao gerar copy via LLM ({type(exc).__name__}); usando fallback")
            return self._fallback_copy(source)

    @staticmethod
    def _fallback_copy(source: str | None = None) -> str:
        """Frase reserva sem citar marketplace errado (oferta do ML não diz "Shopee")."""
        label = SOURCE_LABELS.get(source or "")
        return f"🔥 Achado {label} para conferir!" if label else "🔥 Achado para conferir!"
