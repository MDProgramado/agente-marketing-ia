"""Rodízio das buscas do ciclo: o último uso de cada regra (fonte + busca), no banco.

Guardado em ``app_state`` (chave ``search_rotation:<fonte>:<busca>``, data ISO
em UTC), para o rodízio continuar depois de reiniciar o container. A escolha
fica em ``MarketingAgent._pick_rule``.
"""
from __future__ import annotations

import random
from collections.abc import Iterable
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import SearchRule
from config.settings import engine
from models.db import AppState

PREFIX = "search_rotation:"
# Busca que nunca rodou: vem antes de todas no rodízio.
NEVER = datetime.min.replace(tzinfo=UTC)


def choose(rules: Iterable[SearchRule], used: dict[str, datetime]) -> SearchRule | None:
    """A regra da vez: a categoria há mais tempo sem busca e, nela, a busca mais antiga.

    O último uso da categoria é o da sua busca mais recente (nunca buscada vem
    antes). Empate: sorteio. ``used`` é o último uso por busca (``load``).
    """
    by_category: dict[str, list[SearchRule]] = {}
    for rule in rules:
        by_category.setdefault(rule.category, []).append(rule)
    if not by_category:
        return None

    def last(rule: SearchRule) -> datetime:
        return used.get(rule.query, NEVER)

    recent = {category: max(map(last, group)) for category, group in by_category.items()}
    oldest_use = min(recent.values())
    category = random.choice(sorted(c for c, when in recent.items() if when == oldest_use))
    return oldest(by_category[category], used)


def oldest(rules: Iterable[SearchRule], used: dict[str, datetime]) -> SearchRule | None:
    """A busca usada há mais tempo, sem olhar a categoria (empate: sorteio)."""
    rules = list(rules)
    if not rules:
        return None
    first = min(used.get(r.query, NEVER) for r in rules)
    return random.choice([r for r in rules if used.get(r.query, NEVER) == first])


def _key(source: str, query: str) -> str:
    return f"{PREFIX}{source}:{query}"


def _parse(value: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


async def load(source: str, now: datetime | None = None) -> dict[str, datetime]:
    """Último uso de cada busca da fonte (só as que já rodaram).

    Com ``now``, uma data no futuro (relógio que voltou) é descartada, como um
    valor inválido: senão a categoria sairia do rodízio até o relógio alcançar a
    data gravada. A próxima busca dela grava a data certa.
    """
    prefix = f"{PREFIX}{source}:"
    async with AsyncSession(engine) as session:
        rows = (await session.execute(select(AppState).where(AppState.key.startswith(prefix)))).scalars().all()
    used = {row.key[len(prefix):]: _parse(row.value) for row in rows}
    if now is not None:
        now = now if now.tzinfo else now.replace(tzinfo=UTC)
        used = {query: dt if dt is not None and dt <= now else None for query, dt in used.items()}
    return {query: dt for query, dt in used.items() if dt is not None}


async def mark(source: str, query: str, now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    async with AsyncSession(engine) as session:
        row = await session.get(AppState, _key(source, query))
        if row is None:
            session.add(AppState(key=_key(source, query), value=now.isoformat(), updated_at=now))
        else:
            row.value, row.updated_at = now.isoformat(), now
        await session.commit()
