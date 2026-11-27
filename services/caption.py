"""Legenda dos posts.

Divisão de responsabilidades:
  * o LLM gera SÓ uma frase de copy (gancho), sem números e sem links;
  * o código monta a legenda final com nome, preço, desconto e link curto
    vindos da API da Shopee (``build_post_caption``).

A copy do LLM é sanitizada: URLs, valores em R$ e percentuais são removidos,
e as palavras "promoção"/"queda" só podem aparecer quando a regra de queda
real de preço (``services.scoring.is_real_promotion``) foi satisfeita.
"""
from __future__ import annotations

import html
import re

from loguru import logger
from openai import AsyncOpenAI

from models.schemas import ProductOpportunity

COPY_MAX_CHARS = 280
NAME_MAX_CHARS = 200

_URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(?:com|br|ee|net|io)(?:/\S*)?)", re.I)
_MONEY_RE = re.compile(r"R\$\s*\d[\d.,]*", re.I)
_PCT_RE = re.compile(r"\d+[\d.,]*\s*%")
_PROMO_RE = re.compile(
    r"\b(promo[cç][aã]o|promo[cç][oõ]es|promo|queda|baixou|caiu|menor\s+pre[cç]o)\b",
    re.I,
)


def sanitize_copy(text: str, is_promo: bool) -> str:
    """Remove do texto do LLM tudo que só o código pode afirmar."""
    text = _URL_RE.sub("", text or "")
    text = _MONEY_RE.sub("", text)
    text = _PCT_RE.sub("", text)
    if not is_promo:
        text = _PROMO_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return text.strip()[:COPY_MAX_CHARS]


def format_brl(value: float) -> str:
    """49.9 -> 'R$ 49,90'."""
    whole = f"{value:,.2f}"  # 1,234.56
    return "R$ " + whole.replace(",", "X").replace(".", ",").replace("X", ".")


def build_post_caption(
    product: ProductOpportunity, copy: str, link: str, is_promo: bool
) -> str:
    """Monta a legenda HTML final do post (limite do Telegram: 1024)."""
    # Orçamentos fixos (nome 200 + copy 280 + linhas fixas/link) cabem em 1024
    # mesmo após html.escape, sem nunca cortar preço ou link.
    name = product.product_name[:NAME_MAX_CHARS]
    lines = [f"<b>{html.escape(name)}</b>"]
    clean = sanitize_copy(copy, is_promo)
    if clean:
        lines.append(html.escape(clean))
    lines.append("")
    if is_promo:
        lines.append("🔻 <b>PROMOÇÃO</b>: preço abaixo da média recente")
    if product.price is not None:
        lines.append(f"💰 {format_brl(float(product.price))}")
    if product.discount:
        lines.append(f"🏷️ {int(round(product.discount))}% de desconto na Shopee")
    if product.rating:
        lines.append(f"⭐ {product.rating:.1f}/5")
    lines.append("")
    lines.append(f"👉 {html.escape(link)}")
    return "\n".join(lines)


class CaptionService:
    """Gera a frase de copy via LLM (único uso do LLM no pipeline)."""

    def __init__(self, openai_client: AsyncOpenAI, model: str = "openai/gpt-4o-mini"):
        self.client = openai_client
        self.model = model

    async def generate(self, product: ProductOpportunity, tone: str = "entusiasmado") -> str:
        """Retorna uma frase curta de copy. Fallback fixo se o LLM falhar."""
        prompt = (
            f"Produto: {product.product_name}\n\n"
            "Escreva UMA frase curta (até 160 caracteres) em português para "
            "divulgar este produto num canal de ofertas do Telegram. Use 1 ou 2 "
            "emojis. NÃO cite preço, valores, percentuais, links, nem as palavras "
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
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Falha ao gerar copy via LLM ({type(exc).__name__}); usando fallback")
            return self._fallback_copy()

    @staticmethod
    def _fallback_copy() -> str:
        return "🔥 Achado da Shopee para conferir!"
