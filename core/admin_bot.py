"""Bot de comandos do admin no Telegram (long polling de getUpdates).

Só mensagens do chat ADMIN_CHAT_ID são atendidas; as demais são ignoradas
(e o conteúdo delas nunca vai para o log).

Comandos:
  /feito <lote>  marca o lote do WhatsApp como postado no Canal
  /lotes         lista os lotes entregues que ainda faltam postar
  /cupons        lista cupons pendentes de revisão (vindos do Hermes/MCP)
  /cupom_ok <id> aprova o cupom (passa a valer nos posts)
  /cupom_no <id> rejeita o cupom
  /pendentes     lista posts aguardando aprovação e na fila (máx. 10), com prévia da legenda
  /ver <id>      mostra a legenda completa e detalhes do post
  /aprovar <id>  aprova o post (e libera o item do WhatsApp ligado a ele)
  /rejeitar <id> [motivo]  rejeita o post (e o item do WhatsApp ainda não postado)
  /aprovar_todos aprova só os posts aguardando aprovação vistos no último /pendentes (30 min)
  /ml ...        oferta manual do Mercado Livre (registrado pelo agente; ver docs/MERCADOLIVRE.md)
  /wa_off [motivo], /wa_on, /wa_status  desliga, religa e mostra o envio aos grupos do
                 WhatsApp (registrados pelo agente com WHATSAPP_MODE=waha; docs/WHATSAPP.md)
  /ajuda         mostra os comandos
Os comandos de post reutilizam ``core.operator`` (mesma validação do MCP) e
ficam no audit_log com actor "admin".
Comandos extras podem ser registrados com ``AdminBot.register``.
"""
from __future__ import annotations

import asyncio
import html
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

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
CAPTION_PREVIEW_MAX = 250
MAX_TELEGRAM_MESSAGE = 3900
LISTED_TTL = timedelta(minutes=30)
_TAG_RE = re.compile(r"<[^>]+>")
# Argumentos mostrados no /ajuda.
_USAGE = {
    "feito": "<lote>",
    "cupom_ok": "<id>",
    "cupom_no": "<id>",
    "ver": "<id>",
    "aprovar": "<id>",
    "rejeitar": "<id> [motivo]",
    "wa_off": "[motivo]",
}
_COMMAND = re.compile(r"^/(\w+)(?:@\w+)?(?:\s+(.*))?$", re.S)

Handler = Callable[[str], Awaitable[str | list[str]]]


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


def strip_tags(text: str | None) -> str:
    """Remove tags HTML e decodifica entidades para exibir texto puro ao admin."""
    if not text:
        return ""
    return html.unescape(_TAG_RE.sub("", text))


def _caption_preview(caption: str | None) -> str:
    text = " ".join(strip_tags(caption).split())
    if len(text) <= CAPTION_PREVIEW_MAX:
        return text
    return text[: CAPTION_PREVIEW_MAX - 1].rstrip() + "…"


def split_messages(items: list[str], header: str, max_len: int = MAX_TELEGRAM_MESSAGE) -> list[str]:
    """Divide itens em mensagens <= max_len, quebrando entre itens."""
    messages: list[str] = []
    current = header
    for item in items:
        candidate = f"{current}\n\n{item}" if current else item
        if len(candidate) <= max_len:
            current = candidate
            continue
        if current:
            messages.append(current)
            current = item
        else:
            current = item
        if len(current) > max_len:
            raise ValueError("item de mensagem maior que o limite")
    if current:
        messages.append(current)
    return messages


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


class AdminBot:
    def __init__(self, telegram: TelegramService, admin_chat_id: str | None = None):
        self.telegram = telegram
        self.admin_chat_id = str(admin_chat_id or settings.admin_chat_id)
        self.last_listed: list[int] = []
        self.last_listed_at: datetime | None = None
        self.handlers: dict[str, Handler] = {
            "feito": _cmd_feito,
            "lotes": _cmd_lotes,
            "cupons": _cmd_cupons,
            "cupom_ok": _review(True),
            "cupom_no": _review(False),
            "pendentes": self._cmd_pendentes,
            "ver": self._cmd_ver,
            "aprovar": _cmd_aprovar,
            "rejeitar": _cmd_rejeitar,
            "aprovar_todos": self._cmd_aprovar_todos,
        }
        self.handlers["ajuda"] = self._cmd_ajuda
        self.current_photo: str | None = None

    def register(self, name: str, handler: Handler) -> None:
        self.handlers[name] = handler

    async def _cmd_ajuda(self, _: str) -> str:
        return "Comandos: " + ", ".join(
            f"/{name}" + (f" {_USAGE[name]}" if name in _USAGE else "") for name in sorted(self.handlers)
        )

    async def _cmd_pendentes(self, _: str) -> str | list[str]:
        try:
            posts = await _op(
                "list_pending_posts",
                {"limit": POSTS_LIMIT, "include_caption": True},
                lambda: operator.list_pending_posts(POSTS_LIMIT, include_caption=True),
            )
        except operator.OperatorError as exc:
            self.last_listed = []
            self.last_listed_at = None
            return f"Não foi possível listar os posts: {exc}."
        if not posts:
            self.last_listed = []
            self.last_listed_at = None
            return "Nenhum post aguardando aprovação ou na fila."
        self.last_listed = [p["id"] for p in posts]
        self.last_listed_at = datetime.now(UTC)
        lines = []
        for p in posts:
            status = "⏳ aguardando" if p["status"] == "awaiting_approval" else "🕒 na fila"
            price = f"R$ {p['price']:.2f}" if p["price"] is not None else "sem preço"
            coupon = f"cupom {p['coupon']}" if p["coupon"] else "sem cupom"
            preview = _caption_preview(p.get("caption", ""))
            lines.append(
                f"#{p['id']} · {status} · {p['niche'] or '-'}\n"
                f"{p['product'][:TITLE_MAX]}\n{price} · {coupon}\n{p['link'] or 'sem link'}\n"
                f"Texto: {preview or '(sem legenda)'}"
            )
        messages = split_messages(
            lines,
            "Posts pendentes (/ver <id>, /aprovar <id>, /rejeitar <id> [motivo], /aprovar_todos):",
        )
        return messages[0] if len(messages) == 1 else messages

    async def _cmd_ver(self, arg: str) -> str:
        post_id = _parse_id(arg)
        if post_id is None:
            return "Uso: /ver <número do post>"
        try:
            post = await _op("get_post", {"post_id": post_id}, lambda: operator.get_post(post_id))
        except operator.OperatorError as exc:
            return f"Post #{post_id}: {exc}."
        status_map = {
            "awaiting_approval": "aguardando aprovação",
            "pending": "na fila",
            "published": "publicado",
            "rejected": "rejeitado",
        }
        status = status_map.get(post["status"], post["status"])
        price = f"R$ {post['price']:.2f}" if post["price"] is not None else "sem preço"
        coupon = post["coupon"] or "sem cupom"
        caption = strip_tags(post.get("caption", "")) or "(sem legenda)"
        return (
            f"Post #{post['id']} · {status}\n"
            f"Nicho: {post['niche'] or '-'}\n"
            f"Preço: {price}\n"
            f"Cupom: {coupon}\n"
            f"Link: {post['link'] or 'sem link'}\n\n"
            f"Legenda:\n{caption}"
        )

    async def _cmd_aprovar_todos(self, _: str) -> str:
        if not self.last_listed or self.last_listed_at is None:
            return "Rode /pendentes antes e confira a lista."
        if datetime.now(UTC) - self.last_listed_at > LISTED_TTL:
            self.last_listed = []
            self.last_listed_at = None
            return "Rode /pendentes antes e confira a lista."
        listed_ids = list(self.last_listed)
        self.last_listed = []
        self.last_listed_at = None
        ids: list[int] = []
        failed: list[str] = []
        for post_id in listed_ids:
            try:
                post = await _op("get_post", {"post_id": post_id}, lambda post_id=post_id: operator.get_post(post_id))
            except operator.OperatorError as exc:
                failed.append(f"#{post_id}: {exc}")
                continue
            if post["status"] == "awaiting_approval":
                ids.append(post_id)
        if not ids:
            if failed:
                return "Nenhum post aguardando aprovação na lista vista.\n⚠️ " + "; ".join(failed)
            return "Nenhum post aguardando aprovação na lista vista."
        ok: list[int] = []
        for post_id in ids:
            try:
                await _op(
                    "approve_post",
                    {"post_id": post_id},
                    lambda post_id=post_id: operator.approve_post(post_id),
                )
                ok.append(post_id)
            except operator.OperatorError as exc:
                failed.append(f"#{post_id}: {exc}")
        lines = [f"✅ {len(ok)} aprovado(s)" + (": " + ", ".join(f"#{i}" for i in ok) if ok else "")]
        if failed:
            lines.append(f"⚠️ {len(failed)} falha(s):")
            lines.extend(failed)
        return "\n".join(lines)

    async def handle_update(self, update: dict) -> str | list[str] | None:
        """Processa um update. Retorna resposta(s) enviada(s) (ou None se ignorado)."""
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
        messages = reply if isinstance(reply, list) else [reply]
        for msg in messages:
            try:
                # parse_mode=HTML: "<número>" e campos digitados pelo admin precisam de escape.
                await self.telegram.send_message(self.admin_chat_id, html.escape(msg, quote=False))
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
