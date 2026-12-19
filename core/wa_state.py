"""Estado do envio ao WhatsApp pelo WAHA (tabela ``app_state``) e limites de ritmo.

Fica no banco, e não na memória do agente, para sobreviver a reinícios e para
ser lido pelo dashboard e pelo servidor MCP do Hermes, que não têm a chave do
WAHA. Por isso este módulo não depende de httpx nem do cliente do WAHA.

  * kill switch: com ele ligado nada é enviado até o /wa_on do admin;
  * erros seguidos de envio (zera no primeiro sucesso);
  * último status visto da sessão do WhatsApp.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import delete, func, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import AppState, ScheduledPost

KILL_KEY = "wa_kill_switch"
ERRORS_KEY = "wa_consecutive_errors"
SESSION_KEY = "wa_session"

WORKING = "WORKING"
MAX_REASON = 200

# Aquecimento do número: (até N dias depois do início, máx. por grupo, máx. no total).
WARMUP = ((7, 2, 8), (14, 4, 16))

# Item do WhatsApp que sai pelo WAHA (o da fila assistida tem channel_id "wa:<nicho>").
IS_GROUP_POST = (ScheduledPost.destination == "whatsapp", ScheduledPost.channel_id.like("%@g.us"))
# Saíram ou podem ter saído: contam para os limites.
COUNTED = ("sending", "published", "unknown")


def _utc(dt: datetime) -> datetime:
    """SQLite devolve datetime sem fuso; tudo é gravado em UTC."""
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


# --- app_state ---
async def _read(key: str) -> str | None:
    async with AsyncSession(engine) as session:
        row = await session.get(AppState, key)
        return row.value if row else None


async def _write(key: str, value: str | None) -> None:
    """Grava o valor (None apaga a chave)."""
    if value is None:
        async with AsyncSession(engine) as session:
            await session.execute(delete(AppState).where(AppState.key == key))
            await session.commit()
        return
    change = update(AppState).where(AppState.key == key).values(value=value, updated_at=datetime.now(UTC))
    async with AsyncSession(engine) as session:
        if (await session.execute(change)).rowcount == 0:
            session.add(AppState(key=key, value=value))
        try:
            await session.commit()
        except IntegrityError:
            # O scheduler e o bot do admin criaram a chave ao mesmo tempo.
            await session.rollback()
            await session.execute(change)
            await session.commit()


def _load(raw: str | None) -> dict[str, Any]:
    try:
        data = json.loads(raw or "")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


# --- kill switch ---
@dataclass(frozen=True)
class KillSwitch:
    reason: str
    at: str  # ISO 8601, UTC
    by: str  # "admin" ou "agente"
    notified: bool  # o admin já foi avisado


async def get_kill() -> KillSwitch | None:
    raw = await _read(KILL_KEY)
    if raw is None:
        return None
    # Valor ilegível conta como ligado: na dúvida, não envia.
    data = _load(raw)
    return KillSwitch(
        reason=str(data.get("reason") or "sem motivo"), at=str(data.get("at") or ""),
        by=str(data.get("by") or ""), notified=bool(data.get("notified")),
    )


async def set_kill(reason: str, *, by: str, now: datetime | None = None, notified: bool = False) -> None:
    at = (now or datetime.now(UTC)).isoformat()
    await _write(KILL_KEY, json.dumps(
        {"reason": reason[:MAX_REASON], "at": at, "by": by, "notified": notified}, ensure_ascii=False,
    ))


async def mark_kill_notified() -> None:
    raw = await _read(KILL_KEY)
    if raw is not None:
        await _write(KILL_KEY, json.dumps({**_load(raw), "notified": True}, ensure_ascii=False))


async def clear_kill() -> None:
    """Desliga o kill switch e zera os erros seguidos."""
    await _write(KILL_KEY, None)
    await set_errors(0)


# --- erros seguidos ---
async def get_errors() -> int:
    raw = await _read(ERRORS_KEY)
    return int(raw) if raw and raw.isdigit() else 0


async def set_errors(count: int) -> None:
    await _write(ERRORS_KEY, str(count))


# --- sessão ---
async def record_session(status: str, now: datetime) -> None:
    await _write(SESSION_KEY, json.dumps({"status": status, "at": now.isoformat()}))


async def last_session_status() -> str | None:
    """Último status visto pelo agente (None = ainda não consultou)."""
    return _load(await _read(SESSION_KEY)).get("status")


# --- limites ---
@dataclass(frozen=True)
class Limits:
    per_group: int
    per_day: int
    warmup_day: int | None = None  # dias desde WHATSAPP_WARMUP_START; None = sem aquecimento


def current_limits(now: datetime) -> Limits:
    """Limites de hoje: o MENOR entre o aquecimento e o configurado."""
    per_group, per_day = settings.whatsapp_max_per_group_per_day, settings.whatsapp_max_per_day
    start = settings.whatsapp_warmup_start
    if start is not None:
        # Data de início no futuro também cai na primeira faixa.
        days = (now.astimezone(ZoneInfo(settings.timezone)).date() - start).days
        for until, group_cap, day_cap in WARMUP:
            if days <= until:
                return Limits(min(per_group, group_cap), min(per_day, day_cap), days)
    return Limits(per_group, per_day)


# --- contagens ---
# Um lote (WHATSAPP_BATCH_SIZE) é UMA mensagem: os itens dele têm o mesmo wa_batch_id.
MESSAGES = func.count(func.distinct(func.coalesce(ScheduledPost.wa_batch_id, ScheduledPost.id)))


async def count_by_group(since: datetime) -> dict[str, int]:
    """Mensagens que saíram (ou podem ter saído) por grupo desde ``since``."""
    async with AsyncSession(engine) as session:
        rows = (await session.execute(
            select(ScheduledPost.channel_id, MESSAGES)
            .where(*IS_GROUP_POST, ScheduledPost.status.in_(COUNTED), ScheduledPost.sending_at >= since)
            .group_by(ScheduledPost.channel_id)
        )).all()
    return dict(rows)


async def last_by_group() -> dict[str, datetime]:
    """Horário da última mensagem (certa ou incerta) de cada grupo."""
    async with AsyncSession(engine) as session:
        rows = (await session.execute(
            select(ScheduledPost.channel_id, func.max(ScheduledPost.sending_at))
            .where(*IS_GROUP_POST, ScheduledPost.status.in_(COUNTED), ScheduledPost.sending_at.is_not(None))
            .group_by(ScheduledPost.channel_id)
        )).all()
    return {channel_id: _utc(at) for channel_id, at in rows}


async def highlights_since(channel_id: str, since: datetime) -> int:
    """Destaques do grupo desde ``since``: itens de lote (com linha) que saíram sozinhos.

    /ml, cupom e relâmpago (sem linha) também saem sozinhos, mas não gastam destaque.
    """
    async with AsyncSession(engine) as session:
        return (await session.execute(
            select(func.count(ScheduledPost.id)).where(
                *IS_GROUP_POST, ScheduledPost.channel_id == channel_id, ScheduledPost.wa_batch_id.is_(None),
                ScheduledPost.wa_line != "",
                ScheduledPost.status.in_(COUNTED), ScheduledPost.sending_at >= since,
            )
        )).scalar() or 0


async def last_attempt() -> datetime | None:
    """Horário da última tentativa de envio a qualquer grupo, mesmo que tenha falhado."""
    async with AsyncSession(engine) as session:
        at = (await session.execute(select(func.max(ScheduledPost.sending_at)).where(*IS_GROUP_POST))).scalar()
    return _utc(at) if at else None


async def published_by_group(since: datetime) -> dict[str, int]:
    """Mensagens enviadas com sucesso desde ``since``, pelo nicho do grupo."""
    async with AsyncSession(engine) as session:
        rows = (await session.execute(
            select(ScheduledPost.channel_id, func.min(ScheduledPost.niche), MESSAGES)
            .where(*IS_GROUP_POST, ScheduledPost.status == "published", ScheduledPost.posted_at >= since)
            .group_by(ScheduledPost.channel_id)
        )).all()
    total: dict[str, int] = {}
    for channel_id, niche, count in rows:
        total[niche or channel_id] = total.get(niche or channel_id, 0) + count
    return total


async def idle_since() -> datetime | None:
    """Último envio com sucesso; sem nenhum, a criação do primeiro post de grupo."""
    async with AsyncSession(engine) as session:
        last = (await session.execute(
            select(func.max(ScheduledPost.posted_at)).where(*IS_GROUP_POST, ScheduledPost.status == "published")
        )).scalar()
        if last is None:
            last = (await session.execute(select(func.min(ScheduledPost.created_at)).where(*IS_GROUP_POST))).scalar()
    return _utc(last) if last else None


async def pending_count() -> int:
    async with AsyncSession(engine) as session:
        return (await session.execute(
            select(func.count(ScheduledPost.id)).where(*IS_GROUP_POST, ScheduledPost.status == "pending")
        )).scalar() or 0
