"""Bot de comandos do admin no Telegram (long polling de getUpdates).

Só mensagens do chat ADMIN_CHAT_ID são atendidas; as demais são ignoradas
(e o conteúdo delas nunca vai para o log).

Comandos:
  /feito <lote>  marca o lote do WhatsApp como postado no Canal
  /lotes         lista os lotes entregues que ainda faltam postar
  /cupons        lista cupons pendentes de revisão (vindos do Hermes/MCP)
  /cupom_ok <id> aprova o cupom (passa a valer nos posts)
  /cupom_no <id> rejeita o cupom
  /pendentes     lista posts aguardando aprovação e na fila (máx. 10)
  /aprovar <id>  aprova o post (e libera o item do WhatsApp ligado a ele)
  /rejeitar <id> [motivo]  rejeita o post (e o item do WhatsApp ainda não postado)
  /aprovar_todos aprova os aguardando aprovação listados por /pendentes (máx. 10)
  /ml ...        oferta manual do Mercado Livre (registrado pelo agente; ver docs/MERCADOLIVRE.md)
  /ajuda         mostra os comandos
Os comandos de post reutilizam ``core.operator`` (mesma validação do MCP) e
ficam no audit_log com actor "admin".
Comandos extras podem ser registrados com ``AdminBot.register`` (ex.: o kill
switch do envio automático do WhatsApp).
"""
from __future__ import annotations

import asyncio
import html
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from core import operator
from models.db import AppState, WhatsAppBatch
from services.coupons import pending_coupons, review_coupon
from services.sinks.whatsapp_queue import mark_batch_posted
from services.telegram import TelegramError, TelegramService

OFFSET_KEY = "admin_bot_offset"
ACTOR = "admin"
POSTS_LIMIT = 10
TITLE_MAX = 80
# Argumentos mostrados no /ajuda.
_USAGE = {
    "feito": "<lote>",
    "cupom_ok": "<id>",
    "cupom_no": "<id>",
    "aprovar": "<id>",
    "rejeitar": "<id> [motivo]",
}
_COMMAND = re.compile(r"^/(\w+)(?:@\w+)?(?:\s+(.*))?$", re.S)

Handler = Callable[[str], Awaitable[str]]


async def _get_state(key: str) -> str | None:
    async with AsyncSession(engine) as session:
        row = await session.get(AppState, key)
        return row.value if row else None


async def _set_state(key: str, value: str) -> None:
    async with AsyncSession(engine) as session:
        row = await session.get(AppState, key)
        if row is None:
            session.add(AppState(key=key, value=value))
        else:
            row.value = value
            row.updated_at = datetime.now(UTC)
        await session.commit()


def _parse_id(arg: str) -> int | None:
    """Id numérico do comando (até 9 dígitos: cabe no INTEGER do SQLite)."""
    arg = arg.strip()
    return int(arg) if arg.isdigit() and len(arg) <= 9 else None


async def _cmd_feito(arg: str) -> str:
    batch_id = _parse_id(arg)
    if batch_id is None:
        return "Uso: /feito <número do lote>"
    result = await mark_batch_posted(batch_id)
    if result == "ok":
        return f"✅ Lote #{batch_id} marcado como postado."
    return f"Lote #{batch_id}: {result}."


async def _cmd_lotes(_: str) -> str:
    async with AsyncSession(engine) as session:
        rows = (await session.execute(
            select(WhatsAppBatch).where(WhatsAppBatch.status == "delivered_admin").order_by(WhatsAppBatch.id)
        )).scalars().all()
    if not rows:
        return "Nenhum lote pendente de postagem."
    return "Lotes a postar:\n" + "\n".join(f"#{b.id} · {b.niche} · {b.item_count} oferta(s)" for b in rows)


async def _cmd_cupons(_: str) -> str:
    rows = await pending_coupons()
    if not rows:
        return "Nenhum cupom pendente de revisão."
    lines = []
    for c in rows:
        scope = c.item_id and f"item {c.item_id}" or c.niche and f"nicho {c.niche}" or "todos"
        minimo = f", mín. R$ {c.min_value:.2f}" if c.min_value else ""
        lines.append(f"#{c.id} · {c.code} · {c.source} · {scope}{minimo} · até {c.valid_until:%d/%m %H:%M} UTC")
    return "Cupons para revisar (/cupom_ok <id> ou /cupom_no <id>):\n" + "\n".join(lines)


def _review(approve: bool):
    async def handler(arg: str) -> str:
        name = "cupom_ok" if approve else "cupom_no"
        coupon_id = _parse_id(arg)
        if coupon_id is None:
            return f"Uso: /{name} <número do cupom>"
        result = await review_coupon(coupon_id, approve)
        if result == "ok":
            return f"✅ Cupom #{coupon_id} aprovado." if approve else f"🚫 Cupom #{coupon_id} rejeitado."
        return f"Cupom #{coupon_id}: {result}."

    return handler


async def _op(tool: str, args: dict, fn):
    """Chama a operação pelo ``operator.audited`` com actor "admin"."""
    return await operator.audited(tool, args, fn, actor=ACTOR)


async def _cmd_pendentes(_: str) -> str:
    try:
        posts = await _op("list_pending_posts", {"limit": POSTS_LIMIT},
                          lambda: operator.list_pending_posts(POSTS_LIMIT))
    except operator.OperatorError as exc:
        return f"Não foi possível listar os posts: {exc}."
    if not posts:
        return "Nenhum post aguardando aprovação ou na fila."
    lines = []
    for p in posts:
        status = "⏳ aguardando" if p["status"] == "awaiting_approval" else "🕒 na fila"
        price = f"R$ {p['price']:.2f}" if p["price"] is not None else "sem preço"
        coupon = f"cupom {p['coupon']}" if p["coupon"] else "sem cupom"
        lines.append(
            f"#{p['id']} · {status} · {p['niche'] or '-'}\n"
            f"{p['product'][:TITLE_MAX]}\n{price} · {coupon}\n{p['link'] or 'sem link'}"
        )
    return (
        "Posts pendentes (/aprovar <id>, /rejeitar <id> [motivo], /aprovar_todos):\n\n"
        + "\n\n".join(lines)
    )


async def _cmd_aprovar(arg: str) -> str:
    post_id = _parse_id(arg)
    if post_id is None:
        return "Uso: /aprovar <número do post>"
    try:
        await _op("approve_post", {"post_id": post_id}, lambda: operator.approve_post(post_id))
    except operator.OperatorError as exc:
        return f"Post #{post_id}: {exc}."
    return f"✅ Post #{post_id} aprovado (vai para a fila de publicação)."


async def _cmd_rejeitar(arg: str) -> str:
    parts = arg.split(None, 1)
    post_id = _parse_id(parts[0]) if parts else None
    if post_id is None:
        return "Uso: /rejeitar <número do post> [motivo]"
    reason = parts[1].strip() if len(parts) > 1 else ""
    if len(reason) > operator.MAX_REASON:
        return f"Motivo longo demais: use até {operator.MAX_REASON} caracteres."
    try:
        await _op("reject_post", {"post_id": post_id, "reason": reason},
                  lambda: operator.reject_post(post_id, reason))
    except operator.OperatorError as exc:
        return f"Post #{post_id}: {exc}."
    return f"🚫 Post #{post_id} rejeitado."


async def _cmd_aprovar_todos(_: str) -> str:
    try:
        posts = await _op("list_pending_posts", {"limit": POSTS_LIMIT},
                          lambda: operator.list_pending_posts(POSTS_LIMIT))
    except operator.OperatorError as exc:
        return f"Não foi possível listar os posts: {exc}."
    ids = [p["id"] for p in posts if p["status"] == "awaiting_approval"]
    if not ids:
        return f"Nenhum post aguardando aprovação entre os {POSTS_LIMIT} de /pendentes."
    ok: list[int] = []
    failed: list[str] = []
    for post_id in ids:
        try:
            await _op("approve_post", {"post_id": post_id},
                      lambda post_id=post_id: operator.approve_post(post_id))
            ok.append(post_id)
        except operator.OperatorError as exc:
            failed.append(f"#{post_id}: {exc}")
    lines = [f"✅ {len(ok)} aprovado(s)" + (": " + ", ".join(f"#{i}" for i in ok) if ok else "")]
    if failed:
        lines.append(f"⚠️ {len(failed)} falha(s):")
        lines.extend(failed)
    return "\n".join(lines)


class AdminBot:
    def __init__(self, telegram: TelegramService, admin_chat_id: str | None = None):
        self.telegram = telegram
        self.admin_chat_id = str(admin_chat_id or settings.admin_chat_id)
        self.handlers: dict[str, Handler] = {
            "feito": _cmd_feito,
            "lotes": _cmd_lotes,
            "cupons": _cmd_cupons,
            "cupom_ok": _review(True),
            "cupom_no": _review(False),
            "pendentes": _cmd_pendentes,
            "aprovar": _cmd_aprovar,
            "rejeitar": _cmd_rejeitar,
            "aprovar_todos": _cmd_aprovar_todos,
        }
        self.handlers["ajuda"] = self._cmd_ajuda
        self.current_photo: str | None = None

    def register(self, name: str, handler: Handler) -> None:
        self.handlers[name] = handler

    async def _cmd_ajuda(self, _: str) -> str:
        return "Comandos: " + ", ".join(
            f"/{name}" + (f" {_USAGE[name]}" if name in _USAGE else "") for name in sorted(self.handlers)
        )

    async def handle_update(self, update: dict) -> str | None:
        """Processa um update. Retorna a resposta enviada (ou None se ignorado)."""
        message = update.get("message") or {}
        chat_id = str((message.get("chat") or {}).get("id", ""))
        # Foto com legenda: o comando vem em "caption" e a foto em "photo"
        # (vários tamanhos; o último é o maior).
        text = (message.get("text") or message.get("caption") or "").strip()
        photos = message.get("photo") or []
        self.current_photo = photos[-1].get("file_id") if photos else None
        if not text:
            return None
        if chat_id != self.admin_chat_id:
            logger.warning(f"AdminBot: mensagem ignorada de chat não autorizado ({chat_id})")
            return None
        match = _COMMAND.match(text)
        if not match:
            return None
        name, arg = match.group(1).lower(), match.group(2) or ""
        handler = self.handlers.get(name)
        reply = await handler(arg) if handler else f"Comando desconhecido. {await self._cmd_ajuda('')}"
        try:
            # parse_mode=HTML: "<número>" e campos digitados pelo admin precisam de escape.
            await self.telegram.send_message(self.admin_chat_id, html.escape(reply, quote=False))
        except TelegramError as exc:
            logger.error(f"AdminBot: falha ao responder: {exc}")
        logger.info(f"AdminBot: /{name} executado")
        return reply

    async def poll_once(self, timeout: int = 25) -> int:
        offset = await _get_state(OFFSET_KEY)
        updates = await self.telegram.get_updates(int(offset) if offset else None, timeout=timeout)
        for update in updates:
            try:
                await self.handle_update(update)
            except Exception as exc:  # noqa: BLE001
                logger.error(f"AdminBot: erro ao processar comando: {exc}")
            # Confirma o update mesmo com erro, para não processar duas vezes.
            await _set_state(OFFSET_KEY, str(int(update["update_id"]) + 1))
        return len(updates)

    async def run_loop(self) -> None:
        if not self.admin_chat_id:
            logger.info("AdminBot desligado (ADMIN_CHAT_ID vazio)")
            return
        while True:
            try:
                await self.poll_once()
            except TelegramError as exc:
                logger.warning(f"AdminBot: getUpdates falhou ({exc}); tentando de novo em 30s")
                await asyncio.sleep(30)
            except Exception as exc:  # noqa: BLE001
                logger.error(f"AdminBot: erro inesperado: {exc}")
                await asyncio.sleep(30)
