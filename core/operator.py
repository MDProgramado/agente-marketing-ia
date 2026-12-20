"""Operações do operador (expostas pelo servidor MCP para o Hermes).

Exatamente oito: get_stats, list_pending_posts, approve_post, reject_post,
add_coupon, pause_channel, search_offers e publish_offers. As duas últimas são
executadas pelo agente (core/on_demand.py): aqui só gravam o pedido e esperam.
Cada uma:
  * valida a entrada e levanta ``OperatorError`` com mensagem clara;
  * grava uma linha em ``audit_log`` (ferramenta, argumentos, ok/erro);
  * nunca devolve segredos: nada vem do .env além de nomes de nicho e o
    chat_id dos canais (que não é segredo); nenhum token, chave ou senha.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import case, func, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import GROUPS, resolve_group
from config.settings import engine, settings
from core import wa_state
from core.health import marketplace_errors, problems, published_since
from core.window import window_start
from models.db import (
    AppState,
    AuditLog,
    ChannelPause,
    OnDemandRequest,
    ProductPerformance,
    ScheduledPost,
    StockCandidate,
    WhatsAppBatch,
)
from services.coupons import add_coupon as _add_coupon
from services.coupons import normalize_code

MAX_REASON = 200
COUPON_SOURCES = frozenset({"shopee", "mercadolivre", "amazon"})
_ITEM_ID_RE = re.compile(r"^[0-9A-Za-z:_-]{1,40}$")


class OperatorError(ValueError):
    """Entrada inválida ou operação não permitida no estado atual."""


def _actor(override: str | None = None) -> str:
    raw = override if override is not None else os.environ.get("OPERATOR_ACTOR", "hermes")
    return re.sub(r"[^\w.@-]", "", raw)[:40] or "hermes"


def _clean_args(args: dict[str, Any]) -> str:
    safe = {k: (v[:MAX_REASON] if isinstance(v, str) else v) for k, v in args.items()}
    return json.dumps(safe, ensure_ascii=False, default=str)[:1000]


async def audited(
    tool: str, args: dict[str, Any], fn: Callable[[], Awaitable[Any]], actor: str | None = None
) -> Any:
    """Executa ``fn`` e registra a chamada (sucesso ou erro) em audit_log.

    ``actor`` sobrescreve o OPERATOR_ACTOR só nesta chamada (ex.: "admin" no bot).
    """
    ok, result = True, ""
    try:
        value = await fn()
        result = "ok"
        return value
    except OperatorError as exc:
        ok, result = False, str(exc)[:300]
        raise
    except Exception as exc:  # noqa: BLE001
        ok, result = False, f"erro interno: {type(exc).__name__}"
        raise OperatorError("erro interno ao executar a operação") from None
    finally:
        async with AsyncSession(engine) as session:
            session.add(AuditLog(actor=_actor(actor), tool=tool, args=_clean_args(args), ok=ok, result=result))
            await session.commit()


def _niche_name(channel_id: str | None) -> str:
    for niche, chat in settings.telegram_channels.items():
        if chat == channel_id:
            return niche
    return channel_id or ""


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).isoformat()


# --- estoque por grupo (core/stock.py grava; aqui só se lê) ---
# app_state: última busca do estoque por grupo (ISO, UTC).
STOCK_SEARCH_PREFIX = "stock_group_search:"


# O que conta para a meta do estoque: posts normais do Telegram que saíram ou podem
# ter saído. "flash" é o core.scheduler.FLASH (o Hermes não copia o scheduler).
TARGET_STATUSES = ("sending", "published", "unknown")
FLASH_KIND = "flash"


def target_posts_since(since: datetime) -> tuple:
    """Condições dos posts que contam para a meta desde ``since`` (o canal fica com quem chama).

    Usadas pelo estoque, pelo ``get_stats`` e pelo dashboard, para os três contarem igual.
    """
    return (
        ScheduledPost.destination == "telegram", ScheduledPost.deal_kind != FLASH_KIND,
        ScheduledPost.status.in_(TARGET_STATUSES), ScheduledPost.sending_at >= since,
    )


def stock_target(group: str) -> int:
    """Meta diária do grupo no Telegram: TELEGRAM_TARGET_PER_GROUP_PER_DAY, até o teto do canal."""
    return min(settings.telegram_target_per_group_per_day, settings.max_posts_per_channel_per_day)


def target_day_start(now: datetime) -> datetime:
    """Início do "hoje" da meta: o da janela de postagem em que ``now`` está, não a meia-noite.

    Numa janela que vira a noite, os posts de antes e de depois da meia-noite somam
    no mesmo dia. O estoque, o ``get_stats`` e o dashboard contam desde aqui.
    """
    return window_start(now, settings.posting_hours_start, settings.posting_hours_end, settings.timezone)


async def stock_by_group(now: datetime | None = None) -> dict[str, dict[str, Any]]:
    """Por grupo com canal: candidatas no estoque, publicadas hoje / meta e a última busca."""
    now = now or datetime.now(UTC)
    day_start = target_day_start(now)
    async with AsyncSession(engine) as session:
        stock = dict((await session.execute(
            select(StockCandidate.group, func.count(StockCandidate.id))
            .where(StockCandidate.status == "candidate", StockCandidate.expires_at > now)
            .group_by(StockCandidate.group)
        )).all())
        published = dict((await session.execute(
            select(ScheduledPost.channel_id, func.count(ScheduledPost.id))
            .where(*target_posts_since(day_start))
            .group_by(ScheduledPost.channel_id)
        )).all())
        searches = {
            row.key[len(STOCK_SEARCH_PREFIX):]: row.value
            for row in (await session.execute(
                select(AppState).where(AppState.key.startswith(STOCK_SEARCH_PREFIX))
            )).scalars()
        }
    return {
        group: {
            "candidates": stock.get(group, 0),
            "published_today": published.get(channel, 0),
            "target": stock_target(group),
            "last_search": searches.get(group),
        }
        for group, channel in settings.telegram_channels.items()
    }


# --- 1. get_stats ---
async def get_stats(now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    async with AsyncSession(engine) as session:
        by_status = dict((await session.execute(
            select(ScheduledPost.status, func.count(ScheduledPost.id))
            .where(ScheduledPost.destination == "telegram")
            .group_by(ScheduledPost.status)
        )).all())
        per_channel = (await session.execute(
            select(ScheduledPost.channel_id, func.count(ScheduledPost.id)).where(
                ScheduledPost.status == "published",
                ScheduledPost.destination == "telegram",
                ScheduledPost.posted_at >= now - timedelta(hours=24),
            ).group_by(ScheduledPost.channel_id)
        )).all()
        done, pending = (await session.execute(
            select(
                func.coalesce(func.sum(ProductPerformance.commission_earned), 0.0),
                func.coalesce(func.sum(ProductPerformance.commission_pending), 0.0),
            )
        )).one()
        wa_to_post = (await session.execute(
            select(func.count(WhatsAppBatch.id)).where(WhatsAppBatch.status == "delivered_admin")
        )).scalar() or 0
        paused = (await session.execute(
            select(ChannelPause).where(ChannelPause.paused_until > now)
        )).scalars().all()
    errors, _ = await marketplace_errors("shopee")
    kill = await wa_state.get_kill()
    return {
        "posts_by_status": by_status,
        "published_last_24h": await published_since(now - timedelta(hours=24)),
        "published_last_24h_by_niche": {_niche_name(c): n for c, n in per_channel},
        "awaiting_approval": by_status.get("awaiting_approval", 0),
        "require_approval": settings.require_approval,
        "commission_completed": round(float(done), 2),
        "commission_pending": round(float(pending), 2),
        "whatsapp_batches_to_post": wa_to_post,
        "whatsapp_sent_last_24h_by_group": await wa_state.published_by_group(now - timedelta(hours=24)),
        "whatsapp_kill_switch": {
            "on": kill is not None,
            "reason": kill.reason if kill else None,
            "since": kill.at if kill else None,
        },
        "paused_channels": {_niche_name(p.channel_id): _iso(p.paused_until) for p in paused},
        "shopee_consecutive_errors": errors,
        "problems": await problems(now),
        "stock_by_group": await stock_by_group(now),
    }


# --- 2. list_pending_posts ---
async def list_pending_posts(limit: int = 20, include_caption: bool = False) -> list[dict[str, Any]]:
    if not isinstance(limit, int) or not 1 <= limit <= 100:
        raise OperatorError("limit deve ser um inteiro entre 1 e 100")
    if not isinstance(include_caption, bool):
        raise OperatorError("include_caption deve ser booleano")
    async with AsyncSession(engine) as session:
        rows = (await session.execute(
            select(ScheduledPost)
            .where(
                ScheduledPost.destination == "telegram",
                ScheduledPost.status.in_(("awaiting_approval", "pending")),
            )
            .order_by(ScheduledPost.created_at, ScheduledPost.id)
            .limit(limit)
        )).scalars().all()
    items = []
    for p in rows:
        item = {
            "id": p.id,
            "status": p.status,
            "product": p.product_name[:120],
            "niche": p.niche,
            "price": p.price,
            "coupon": p.coupon_code,
            "deal_kind": p.deal_kind,
            "link": p.affiliate_link,
            "created_at": _iso(p.created_at),
        }
        if include_caption:
            item["caption"] = p.caption or ""
        items.append(item)
    return items


def _post_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise OperatorError("post_id deve ser um inteiro positivo")
    return value


async def get_post(post_id: int) -> dict[str, Any]:
    post_id = _post_id(post_id)
    async with AsyncSession(engine) as session:
        post = await session.get(ScheduledPost, post_id)
    if post is None:
        raise OperatorError(f"post {post_id} não existe")
    return {
        "id": post.id,
        "status": post.status,
        "niche": post.niche,
        "product": post.product_name,
        "price": post.price,
        "coupon": post.coupon_code,
        "link": post.affiliate_link,
        "deal_kind": post.deal_kind,
        "caption": post.caption or "",
    }


# --- 3. approve_post ---
async def approve_post(post_id: int, now: datetime | None = None) -> dict[str, Any]:
    post_id = _post_id(post_id)
    now = now or datetime.now(UTC)
    async with AsyncSession(engine) as session:
        result = await session.execute(
            update(ScheduledPost)
            .where(ScheduledPost.id == post_id, ScheduledPost.status == "awaiting_approval")
            # O prazo da fila conta a partir da aprovação, não da criação.
            .values(status="pending", scheduled_time=now)
        )
        if result.rowcount == 1:
            # Libera o item do WhatsApp ligado a este post: o de grupo (WAHA) vai
            # para a fila de envio, o da fila assistida espera o lote. Decide pelo
            # destino do item: o Hermes chama isto sem o .env do agente.
            await session.execute(
                update(ScheduledPost)
                .where(ScheduledPost.parent_post_id == post_id, ScheduledPost.status == "wa_held")
                .values(
                    status=case((ScheduledPost.channel_id.like("%@g.us"), "pending"), else_="wa_queued"),
                    created_at=now, scheduled_time=now,
                )
            )
        await session.commit()
        if result.rowcount != 1:
            post = await session.get(ScheduledPost, post_id)
            if post is None:
                raise OperatorError(f"post {post_id} não existe")
            raise OperatorError(f"post {post_id} não está aguardando aprovação (status: {post.status})")
    return {"id": post_id, "status": "pending"}


# --- 4. reject_post ---
async def reject_post(post_id: int, reason: str = "") -> dict[str, Any]:
    post_id = _post_id(post_id)
    if not isinstance(reason, str) or len(reason) > MAX_REASON:
        raise OperatorError(f"reason deve ser texto de até {MAX_REASON} caracteres")
    async with AsyncSession(engine) as session:
        result = await session.execute(
            update(ScheduledPost)
            .where(ScheduledPost.id == post_id, ScheduledPost.status.in_(("awaiting_approval", "pending")))
            .values(status="rejected")
        )
        if result.rowcount == 1:
            # Rejeita junto o item do WhatsApp ainda não postado.
            await session.execute(
                update(ScheduledPost)
                .where(
                    ScheduledPost.parent_post_id == post_id,
                    ScheduledPost.status.in_(("wa_held", "wa_queued", "pending")),
                )
                .values(status="rejected")
            )
        await session.commit()
        if result.rowcount != 1:
            post = await session.get(ScheduledPost, post_id)
            if post is None:
                raise OperatorError(f"post {post_id} não existe")
            raise OperatorError(f"post {post_id} não pode ser rejeitado (status: {post.status})")
    return {"id": post_id, "status": "rejected"}


# --- 5. add_coupon ---
def _parse_dt(value: Any) -> datetime:
    if not isinstance(value, str):
        raise OperatorError("valid_until deve ser texto ISO 8601, ex.: 2026-12-01T23:59:00-03:00")
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise OperatorError("valid_until inválido: use ISO 8601, ex.: 2026-12-01T23:59:00-03:00") from None
    if dt.tzinfo is None:
        raise OperatorError("valid_until precisa de fuso horário, ex.: -03:00")
    return dt


async def add_coupon(
    code: str,
    valid_until: str,
    niche: str | None = None,
    item_id: str | None = None,
    min_value: float | None = None,
    description: str = "",
    source: str = "shopee",
) -> dict[str, Any]:
    """Cupom vindo do operador (Hermes) entra como pending_review: só vai ao
    público depois de /cupom_ok do admin no bot."""
    if source not in COUPON_SOURCES:
        raise OperatorError(f"source inválido: {source!r}; válidos: {sorted(COUPON_SOURCES)}")
    try:
        code = normalize_code(code if isinstance(code, str) else "")
    except ValueError as exc:
        raise OperatorError(str(exc)) from None
    until = _parse_dt(valid_until)
    if niche is not None:
        # O escopo do cupom é o grupo de destino ("pet" vale como "grupo_pet").
        group = resolve_group(niche) if isinstance(niche, str) else None
        if group is None:
            raise OperatorError(f"grupo desconhecido: {niche!r}; válidos: {sorted(GROUPS)}")
        niche = group
    if item_id is not None and not _ITEM_ID_RE.match(str(item_id)):
        raise OperatorError("item_id inválido")
    if min_value is not None and (not isinstance(min_value, (int, float)) or not 0 <= min_value <= 100_000):
        raise OperatorError("min_value deve ser um número entre 0 e 100000")
    if not isinstance(description, str) or len(description) > MAX_REASON:
        raise OperatorError(f"description deve ter até {MAX_REASON} caracteres")
    try:
        coupon = await _add_coupon(
            code, until, source=source, min_value=min_value, description=description,
            niche=niche, item_id=str(item_id) if item_id is not None else None,
            status="pending_review",
        )
    except ValueError as exc:
        raise OperatorError(str(exc)) from None
    return {
        "id": coupon.id, "code": coupon.code, "valid_until": _iso(coupon.valid_until), "niche": coupon.niche,
        "source": coupon.source, "status": coupon.status,
        "next_step": f"o admin precisa aprovar no bot: /cupom_ok {coupon.id}",
    }


# --- 6. pause_channel ---
async def pause_channel(niche: str, hours: float, reason: str = "", now: datetime | None = None) -> dict[str, Any]:
    """Pausa o canal do grupo por ``hours`` horas (0 = retomar agora; máx. 720)."""
    now = now or datetime.now(UTC)
    niche = (resolve_group(niche) if isinstance(niche, str) else None) or niche
    if niche not in settings.telegram_channels:
        raise OperatorError(f"grupo sem canal configurado: {niche!r}; com canal: {sorted(settings.telegram_channels)}")
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not 0 <= hours <= 720:
        raise OperatorError("hours deve ser um número entre 0 (retomar) e 720")
    if not isinstance(reason, str) or len(reason) > MAX_REASON:
        raise OperatorError(f"reason deve ter até {MAX_REASON} caracteres")
    channel_id = settings.telegram_channels[niche]
    async with AsyncSession(engine) as session:
        row = await session.get(ChannelPause, channel_id)
        if hours == 0:
            if row is not None:
                await session.delete(row)
            await session.commit()
            return {"niche": niche, "paused_until": None}
        until = now + timedelta(hours=float(hours))
        if row is None:
            session.add(ChannelPause(channel_id=channel_id, paused_until=until, reason=reason))
        else:
            row.paused_until, row.reason, row.updated_at = until, reason, now
        await session.commit()
    return {"niche": niche, "paused_until": until.isoformat()}


# --- 7 e 8. busca e publicação sob demanda (executadas pelo agente: core/on_demand.py) ---
# O MCP não tem as chaves da Shopee, do ml_service nem do bot: grava o pedido e
# espera o agente gravar o resultado no banco.
OFFER_TTL = timedelta(hours=2)
SEARCHES_PER_HOUR = 10
MAX_OFFERS = 10
WAIT_SECONDS = 100.0
POLL_SECONDS = 1.0
SEARCH_SOURCES = frozenset({"shopee", "mercadolivre", "ambos"})
_PUBLIC_ID_RE = re.compile(r"^b([1-9]\d{0,9})$")


def public_offer_id(row_id: int) -> str:
    return f"b{row_id}"


async def _request_and_wait(kind: str, args: dict[str, Any]) -> dict[str, Any]:
    async with AsyncSession(engine) as session:
        request = OnDemandRequest(kind=kind, args=json.dumps(args, ensure_ascii=False), actor=_actor())
        session.add(request)
        await session.commit()
        await session.refresh(request)
        request_id = request.id
    deadline = asyncio.get_running_loop().time() + WAIT_SECONDS
    while True:
        async with AsyncSession(engine) as session:
            row = await session.get(OnDemandRequest, request_id)
            if row.status == "done":
                return json.loads(row.result or "{}")
            if row.status == "error":
                raise OperatorError(f"o agente não conseguiu concluir o pedido: {row.error}")
        if asyncio.get_running_loop().time() >= deadline:
            break
        await asyncio.sleep(POLL_SECONDS)
    async with AsyncSession(engine) as session:
        gave_up = await session.execute(
            update(OnDemandRequest)
            .where(OnDemandRequest.id == request_id, OnDemandRequest.status == "queued")
            .values(status="expired", finished_at=datetime.now(UTC))
        )
        await session.commit()
    if gave_up.rowcount:
        raise OperatorError(f"o agente não respondeu em {WAIT_SECONDS:.0f} s; ele está rodando? Nada foi feito")
    raise OperatorError(
        f"o agente ainda está processando o pedido {request_id} (mais de {WAIT_SECONDS:.0f} s); "
        "o resultado fica registrado, tente de novo em instantes"
    )


async def search_offers(query: str, source: str = "ambos", limit: int = 5,
                        now: datetime | None = None) -> dict[str, Any]:
    """Busca ofertas sem publicar: categoria (ex.: "beleza") ou termo livre (ex.: "air fryer")."""
    now = now or datetime.now(UTC)
    if not isinstance(query, str) or not 2 <= len(query.strip()) <= 80:
        raise OperatorError("query deve ter de 2 a 80 caracteres (categoria ou termo de busca)")
    if source not in SEARCH_SOURCES:
        raise OperatorError(f"source deve ser um de {sorted(SEARCH_SOURCES)}")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_OFFERS:
        raise OperatorError(f"limit deve ser um inteiro entre 1 e {MAX_OFFERS}")
    async with AsyncSession(engine) as session:
        recent = (await session.execute(
            select(func.count(OnDemandRequest.id)).where(
                OnDemandRequest.kind == "search", OnDemandRequest.created_at >= now - timedelta(hours=1),
            )
        )).scalar() or 0
    if recent >= SEARCHES_PER_HOUR:
        raise OperatorError(f"limite de {SEARCHES_PER_HOUR} buscas por hora atingido; tente mais tarde")
    return await _request_and_wait("search", {"query": query.strip(), "source": source, "limit": limit})


async def publish_offers(ids: list[str]) -> dict[str, Any]:
    """Publica, pelo fluxo normal do agente, ofertas de uma busca recente (ids "b1", "b2"...)."""
    if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_OFFERS:
        raise OperatorError(f"ids deve ser uma lista de 1 a {MAX_OFFERS} ids (ex.: [\"b1\", \"b3\"])")
    clean: list[str] = []
    for value in ids:
        if not isinstance(value, str) or not _PUBLIC_ID_RE.match(value.strip().lower()):
            raise OperatorError(f"id inválido: {value!r}; use os ids devolvidos por search_offers (ex.: b1)")
        if value.strip().lower() not in clean:
            clean.append(value.strip().lower())
    return await _request_and_wait("publish", {"ids": clean})
