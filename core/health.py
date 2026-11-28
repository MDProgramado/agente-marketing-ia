"""Saúde do agente: erros seguidos do marketplace e lista de problemas.

``problems()`` devolve frases curtas, só quando há algo errado (lista vazia =
tudo bem). É usada pelo get_stats do MCP, por ``/api/problems`` no dashboard e
por ``scripts/health_check.py`` (cron do Hermes com ``--no-agent``: saída vazia
= silêncio).
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import AppState, ScheduledPost


def _key(source: str, what: str) -> str:
    return f"{source}_{what}"


async def _get(session: AsyncSession, key: str) -> str | None:
    row = await session.get(AppState, key)
    return row.value if row else None


async def _put(session: AsyncSession, key: str, value: str) -> None:
    row = await session.get(AppState, key)
    if row is None:
        session.add(AppState(key=key, value=value))
    else:
        row.value = value
        row.updated_at = datetime.now(UTC)


async def record_marketplace_result(source: str, ok: bool, error: str = "") -> int:
    """Conta erros SEGUIDOS de busca no marketplace (zera no primeiro sucesso)."""
    async with AsyncSession(engine) as session:
        current = int(await _get(session, _key(source, "consecutive_errors")) or 0)
        current = 0 if ok else current + 1
        await _put(session, _key(source, "consecutive_errors"), str(current))
        if not ok:
            # Só o começo da mensagem: erros da API não carregam segredos, mas não precisamos do resto.
            await _put(session, _key(source, "last_error"), error[:160])
        await session.commit()
    return current


async def marketplace_errors(source: str = "shopee") -> tuple[int, str]:
    async with AsyncSession(engine) as session:
        count = int(await _get(session, _key(source, "consecutive_errors")) or 0)
        last = await _get(session, _key(source, "last_error")) or ""
    return count, last


async def published_since(since: datetime) -> int:
    async with AsyncSession(engine) as session:
        return (await session.execute(
            select(func.count(ScheduledPost.id)).where(
                ScheduledPost.status == "published",
                ScheduledPost.destination == "telegram",
                ScheduledPost.posted_at >= since,
            )
        )).scalar() or 0


async def problems(now: datetime | None = None) -> list[str]:
    now = now or datetime.now(UTC)
    found: list[str] = []

    if await published_since(now - timedelta(hours=24)) == 0:
        found.append("Nenhum post publicado no Telegram nas últimas 24h.")

    errors, last = await marketplace_errors("shopee")
    if errors >= settings.shopee_error_alert_threshold:
        found.append(f"Shopee: {errors} erros seguidos na busca de produtos (último: {last or 'n/d'}).")

    async with AsyncSession(engine) as session:
        unknown = (await session.execute(
            select(func.count(ScheduledPost.id)).where(
                ScheduledPost.status == "unknown",
                ScheduledPost.sending_at >= now - timedelta(hours=24),
            )
        )).scalar() or 0
    if unknown:
        found.append(f"{unknown} post(s) com envio incerto (status unknown) nas últimas 24h: confira os canais.")

    if settings.heartbeat_path:
        path = Path(settings.heartbeat_path)
        if not path.exists():
            found.append("Heartbeat do agente não encontrado (o agente está rodando?).")
        else:
            age = now.timestamp() - path.stat().st_mtime
            if age > 1800:
                found.append(f"Agente sem heartbeat há {int(age // 60)} min (scheduler travado?).")
    return found
