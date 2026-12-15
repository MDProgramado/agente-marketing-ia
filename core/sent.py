"""Registro de envio (``sent_product``): base do cooldown de republicação.

Um registro por produto e grupo de destino: o envio num grupo não bloqueia o
mesmo produto nos outros. Só conta o que o público pode ter visto: o registro é gravado quando o post
vira ``published`` (ou ``unknown``, que pode ter saído). Post rejeitado,
expirado ou que falhou não bloqueia o produto.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import GROUPS
from models.db import ScheduledPost, SentProduct


def sent_key(source: str | None, item_id: str | None, group: str | None = None) -> str:
    """Chave de dedup: produto e grupo de destino (``itemId@grupo``; ML: ``fonte:id@grupo``).

    Sem ``group``, a chave antiga (de antes dos grupos), sem o sufixo.
    """
    item = item_id or ""
    key = item if (source or "shopee") == "shopee" else f"{source}:{item}"
    return f"{key}@{group}" if group else key


async def record_sent(session: AsyncSession, post: ScheduledPost, when: datetime) -> None:
    """Atualiza (ou cria) o último envio do produto do post. Não faz commit."""
    if not post.item_id:
        return
    # Post de antes dos grupos (niche = nicho antigo): chave sem grupo, que bloqueia todos os grupos.
    key = sent_key(post.source, post.item_id, post.niche if post.niche in GROUPS else None)
    sent = (await session.execute(select(SentProduct).where(SentProduct.item_id == key))).scalars().first()
    if sent is None:
        sent = SentProduct(item_id=key, product_name=post.product_name, sent_at=when)
        session.add(sent)
    sent.product_name, sent.niche = post.product_name, post.niche
    sent.last_sent_at, sent.last_sent_price = when, post.price
