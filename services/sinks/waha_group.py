"""WahaGroupSink: envia cada oferta ao grupo do WhatsApp do nicho, pelo WAHA.

Só com WHATSAPP_MODE=waha. Envio NÃO OFICIAL: pode banir o número (docs/WHATSAPP.md).

Laço próprio (WHATSAPP_TICK_SECONDS), independente do scheduler do Telegram. A
cada rodada, no máximo UMA mensagem, num grupo dentro de todos os limites
(janela de horário, total do dia, por grupo por dia, intervalo por grupo e
intervalo entre quaisquer dois envios):
  * WHATSAPP_BATCH_SIZE=1: o post ``pending`` mais antigo, com foto;
  * com lote (padrão 5): até N ofertas prontas do grupo numa mensagem de texto
    (uma linha por oferta, com o link curto próprio "wa"). Lote incompleto só
    sai perto do fim da janela ou do prazo dos itens. As ofertas de maior score
    do dia (WHATSAPP_HIGHLIGHTS_PER_DAY por grupo) saem sozinhas, com foto.
    Um lote conta como UMA mensagem nos limites.

Um post nunca é reenviado (como no Telegram, core/scheduler.py):
``pending → sending`` é gravado ANTES do envio; depois vira ``published``,
``failed`` (comprovadamente não saiu) ou ``unknown`` (pode ter saído).

Kill switch (core/wa_state.py): liga sozinho com a sessão do WhatsApp caída ou
com 3 erros seguidos, avisa o admin uma vez e só sai com /wa_on. WAHA fora do
ar ou sessão ainda iniciando (STARTING: reinício da VPS) contam como erro, no
máximo um a cada 5 min: só desligam depois de uns 10 min parados.

Desligamento (``request_stop``): a mensagem que já está saindo termina; a que
ainda não saiu volta para a fila.
"""
from __future__ import annotations

import asyncio
import contextlib
import html
import random
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

from loguru import logger
from sqlalchemy import or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import group_label
from config.settings import engine, settings
from core import wa_state
from core.scheduler import FLASH
from core.window import in_posting_window, start_of_local_day, window_end
from models.db import ScheduledPost, StockCandidate
from services.sinks.base import Sink
from services.telegram import TelegramError, TelegramService
from services.waha import WahaClient, WahaError, sniff_mimetype
from services.whatsapp_format import build_group_batch, day_period

MAX_ERRORS = 3
STATUS_CACHE = timedelta(seconds=60)
# WAHA fora do ar conta no máximo um erro por intervalo (a rodada é curta).
OUTAGE_INTERVAL = timedelta(minutes=5)
TYPING_SECONDS = (2.0, 4.0)
JITTER = 0.30
STARTING = "STARTING"
MAX_PHOTO_BYTES = 5 * 1024 * 1024


def group_names() -> dict[str, str]:
    """JID → nicho(s), para exibir o grupo de forma legível."""
    names: dict[str, list[str]] = {}
    for niche, jid in settings.whatsapp_groups.items():
        names.setdefault(jid, []).append(niche)
    return {jid: "/".join(niches) for jid, niches in names.items()}


def _is_url(image: str) -> bool:
    return image.startswith(("https://", "http://"))


class WahaGroupSink(Sink):
    name = "waha_group"

    def __init__(
        self, telegram: TelegramService, client: WahaClient, admin_chat_id: str | None = None,
        *, rng: random.Random | None = None,
    ):
        self.telegram = telegram
        self.client = client
        self.admin_chat_id = settings.admin_chat_id if admin_chat_id is None else admin_chat_id
        self.rng = rng or random.Random()
        self._status: tuple[datetime, str] | None = None
        self._jitter = self._draw_jitter()
        self._outage_at: datetime | None = None
        self._stop = asyncio.Event()

    def _draw_jitter(self) -> float:
        return self.rng.uniform(1 - JITTER, 1 + JITTER)

    # --- avisos e kill switch ---
    async def _notify(self, text: str) -> bool:
        try:
            await self.telegram.send_message(self.admin_chat_id, html.escape(text, quote=False))
            return True
        except TelegramError as exc:
            logger.error(f"WhatsApp: falha ao avisar o admin: {exc}")
            return False

    async def _notify_kill(self) -> None:
        """Avisa o admin do kill switch uma vez (tenta de novo no próximo tick se falhar)."""
        kill = await wa_state.get_kill()
        if kill is None or kill.notified:
            return
        if await self._notify(
            f"🚨 WhatsApp: envio aos grupos DESLIGADO. Motivo: {kill.reason}\n"
            "Resolva (docs/WHATSAPP.md) e mande /wa_on."
        ):
            await wa_state.mark_kill_notified()

    async def _kill(self, reason: str, now: datetime) -> None:
        logger.error(f"⛔ WhatsApp desligado (kill switch): {reason}")
        await wa_state.set_kill(reason, by="agente", now=now)
        await self._notify_kill()

    async def _count_error(self, reason: str, now: datetime) -> None:
        errors = await wa_state.get_errors() + 1
        await wa_state.set_errors(errors)
        logger.error(f"❌ WhatsApp: erro {errors}/{MAX_ERRORS}: {reason}")
        if errors >= MAX_ERRORS:
            await self._kill(f"{errors} erros seguidos (último: {reason})", now)

    async def _count_outage(self, reason: str, now: datetime) -> None:
        """Erro por o WAHA estar fora do ar ou iniciando."""
        if self._outage_at is not None and now - self._outage_at < OUTAGE_INTERVAL:
            return
        self._outage_at = now
        await self._count_error(reason, now)

    # --- sessão ---
    async def _session_status(self, now: datetime) -> str:
        """Status da sessão, com cache de 60 s. O que foi visto fica no banco (saúde/dashboard)."""
        if self._status and timedelta(0) <= now - self._status[0] < STATUS_CACHE:
            return self._status[1]
        try:
            status = await self.client.session_status()
        except WahaError as exc:
            self._status = None
            await wa_state.record_session(f"erro ({exc.code})", now)
            raise
        self._status = (now, status)
        await wa_state.record_session(status, now)
        return status

    # --- escolha ---
    async def _free_groups(self, now: datetime) -> list[str]:
        """Grupos que podem receber uma mensagem agora (todos os limites)."""
        limits = wa_state.current_limits(now)
        sent = await wa_state.count_by_group(start_of_local_day(now, settings.timezone))
        if sum(sent.values()) >= limits.per_day:
            return []
        # Tentativa que falhou também espera: 3 falhas não saem em sequência.
        attempt = await wa_state.last_attempt()
        gap = timedelta(seconds=settings.whatsapp_min_seconds_between * self._jitter)
        if attempt is not None and now - attempt < gap:
            return []
        last = await wa_state.last_by_group()
        group_gap = timedelta(minutes=settings.whatsapp_min_minutes_per_group)
        return [
            jid for jid in set(settings.whatsapp_groups.values())
            if sent.get(jid, 0) < limits.per_group and (jid not in last or now - last[jid] >= group_gap)
        ]

    @staticmethod
    def _ready(now: datetime, free: list[str]) -> tuple:
        """Itens prontos para sair. O scheduler já expira estes casos; aqui é a garantia na hora do envio."""
        oldest = now - timedelta(hours=settings.whatsapp_item_ttl_hours)
        flash_cutoff = now + timedelta(minutes=settings.flash_min_remaining_minutes)
        return (
            ScheduledPost.destination == "whatsapp",
            ScheduledPost.status == "pending",
            ScheduledPost.channel_id.in_(free),
            ScheduledPost.scheduled_time <= now,
            ScheduledPost.scheduled_time >= oldest,
            or_(ScheduledPost.coupon_code.is_(None), ScheduledPost.coupon_valid_until > now),
            or_(ScheduledPost.deal_kind != FLASH, ScheduledPost.deal_ends_at >= flash_cutoff),
        )

    async def _next_post(self, now: datetime) -> ScheduledPost | None:
        """O pendente mais antigo de um grupo dentro de todos os limites."""
        free = await self._free_groups(now)
        if not free:
            return None
        async with AsyncSession(engine, expire_on_commit=False) as session:
            return (await session.execute(
                select(ScheduledPost).where(*self._ready(now, free))
                .order_by(ScheduledPost.scheduled_time, ScheduledPost.id)
                .limit(1)
            )).scalars().first()

    async def _next_send(self, now: datetime) -> tuple[str, list[ScheduledPost]] | None:
        """O que sai agora: ("single", [post]) com foto ou ("batch", [posts]) num texto só."""
        if settings.whatsapp_batch_size <= 1:
            post = await self._next_post(now)
            return ("single", [post]) if post is not None else None
        free = await self._free_groups(now)
        if not free:
            return None
        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (await session.execute(
                select(ScheduledPost).where(*self._ready(now, free))
                .order_by(ScheduledPost.scheduled_time, ScheduledPost.id)
            )).scalars().all()
        by_group: dict[str, list[ScheduledPost]] = {}
        for post in rows:  # o grupo com o item mais antigo primeiro
            by_group.setdefault(post.channel_id, []).append(post)
        for jid, items in by_group.items():
            choice = await self._choose(jid, items, now)
            if choice is not None:
                return choice
        return None

    async def _choose(
        self, jid: str, items: list[ScheduledPost], now: datetime,
    ) -> tuple[str, list[ScheduledPost]] | None:
        # Sem linha de lote (/ml, cupom, relâmpago): sai sozinho, com foto, sem esperar o lote.
        solo = [p for p in items if not p.wa_line]
        if solo:
            return "single", solo[:1]
        day_start = start_of_local_day(now, settings.timezone)
        top = max(items, key=lambda p: (p.score or 0, -p.id))
        highlights = settings.whatsapp_highlights_per_day
        if (highlights and await wa_state.highlights_since(jid, day_start) < highlights
                and await self._top_of_day(jid, top, day_start)):
            return "single", [top]
        size = settings.whatsapp_batch_size
        if len(items) >= size:
            return "batch", items[:size]
        # Lote incompleto: só no fim da janela ou perto do prazo do item mais antigo.
        end = window_end(now, settings.posting_hours_start, settings.posting_hours_end, settings.timezone)
        closing = end - now <= timedelta(minutes=max(settings.whatsapp_min_minutes_per_group, 30))
        oldest = items[0].scheduled_time
        oldest = oldest if oldest.tzinfo else oldest.replace(tzinfo=UTC)
        expiring = now - oldest >= timedelta(hours=settings.whatsapp_item_ttl_hours) - timedelta(hours=1)
        if closing or expiring:
            return "batch", items
        return None

    @staticmethod
    async def _top_of_day(jid: str, top: ScheduledPost, day_start: datetime) -> bool:
        """``top`` está entre as WHATSAPP_HIGHLIGHTS_PER_DAY de maior score do grupo hoje (fila + estoque).

        Da fila, só os itens de lote (os que saem sozinhos de qualquer jeito não
        disputam); do estoque, as candidatas achadas ou renovadas hoje.
        """
        niches = [niche for niche, group_jid in settings.whatsapp_groups.items() if group_jid == jid]
        async with AsyncSession(engine) as session:
            queued = (await session.execute(
                select(ScheduledPost.score).where(
                    *wa_state.IS_GROUP_POST, ScheduledPost.channel_id == jid, ScheduledPost.created_at >= day_start,
                    ScheduledPost.wa_line != "",
                )
            )).scalars().all()
            stock = (await session.execute(
                select(StockCandidate.score).where(
                    StockCandidate.group.in_(niches), StockCandidate.status == "candidate",
                    StockCandidate.updated_at >= day_start,
                )
            )).scalars().all()
        scores = sorted((s or 0 for s in [*queued, *stock]), reverse=True)
        limit = settings.whatsapp_highlights_per_day
        return len(scores) < limit or (top.score or 0) >= scores[limit - 1]

    # --- envio ---
    @staticmethod
    async def _move(post_id: int, from_status: str, **values) -> bool:
        """UPDATE condicional ao status atual. True só para quem mudou a linha."""
        async with AsyncSession(engine) as session:
            result = await session.execute(
                update(ScheduledPost)
                .where(ScheduledPost.id == post_id, ScheduledPost.status == from_status)
                .values(**values)
            )
            await session.commit()
        return result.rowcount == 1

    async def _telegram_photo(self, post: ScheduledPost) -> tuple[bytes, str] | None:
        """(bytes, mimetype) da foto mandada no /ml, que é um file_id do Telegram.

        O WAHA só baixa URL, e a do Telegram tem o token do bot: quem baixa é o
        agente. None (o post sai só com texto) se não houver foto ou ela falhar.
        """
        if not post.image_url or _is_url(post.image_url):
            return None
        try:
            data = await self.telegram.download_file(post.image_url, MAX_PHOTO_BYTES)
            mimetype = sniff_mimetype(data)
            if mimetype is None:
                raise TelegramError("a foto não é JPEG nem PNG")
        except Exception as exc:  # noqa: BLE001
            # De erro inesperado, só o tipo: a mensagem poderia trazer a URL com o token.
            reason = str(exc) if isinstance(exc, TelegramError) else type(exc).__name__
            logger.warning(f"WhatsApp: post {post.id} vai só com texto, a foto não pôde ser usada ({reason})")
            return None
        return data, mimetype

    async def send(  # type: ignore[override]
        self, post: ScheduledPost, photo: tuple[bytes, str] | None = None
    ) -> str:
        """Envia foto + legenda (ou só texto, sem imagem). Retorna o id da mensagem."""
        if _is_url(post.image_url):
            return await self.client.send_image(post.channel_id, post.image_url, post.caption)
        if photo is not None:
            return await self.client.send_image_data(post.channel_id, *photo, post.caption)
        return await self.client.send_text(post.channel_id, post.caption)

    async def _type(self, post: ScheduledPost) -> None:
        try:
            await self.client.typing(post.channel_id, self.rng.uniform(*TYPING_SECONDS))
        except WahaError as exc:
            logger.debug(f"WhatsApp: digitação não simulada ({exc})")

    async def process(self, now: datetime | None = None) -> int:
        """Um tick: envia no máximo uma mensagem. Retorna quantas saíram (0 ou 1)."""
        now = now or datetime.now(UTC)
        await self._notify_kill()
        status, status_error = "", None
        try:
            status = await self._session_status(now)
        except WahaError as exc:
            status_error = exc

        if await wa_state.get_kill() is not None:
            return 0
        if not in_posting_window(now, settings.posting_hours_start, settings.posting_hours_end, settings.timezone):
            return 0
        choice = await self._next_send(now)
        if choice is None:
            return 0
        kind, posts = choice

        if status_error is not None:
            if status_error.transient:
                await self._count_outage(str(status_error), now)
            else:
                await self._kill(f"o WAHA recusou a consulta da sessão: {status_error}", now)
            return 0
        if status == STARTING:
            await self._count_outage("sessão do WhatsApp ainda iniciando (STARTING)", now)
            return 0
        if status != wa_state.WORKING:
            await self._kill(f"sessão do WhatsApp em {status} (esperado: {wa_state.WORKING})", now)
            return 0

        if kind == "batch":
            return await self._send_batch(posts, now)
        post = posts[0]
        photo = await self._telegram_photo(post)
        if self._stop.is_set():
            return 0
        if not await self._move(post.id, "pending", status="sending", sending_at=now):
            return 0  # rejeitado ou expirado neste instante
        await self._type(post)
        if self._stop.is_set() or await wa_state.get_kill() is not None:
            # Desligamento ou /wa_off durante a digitação: nada saiu ainda, o post volta para a fila.
            await self._move(post.id, "sending", status="pending", sending_at=None)
            return 0
        return await self._deliver(post, photo, now)

    async def _deliver(self, post: ScheduledPost, photo: tuple[bytes, str] | None, now: datetime) -> int:
        self._jitter = self._draw_jitter()
        try:
            message_id = await self.send(post, photo)
        except Exception as exc:  # noqa: BLE001
            known = isinstance(exc, WahaError)
            # Erro inesperado também é incerto: nunca reenvia.
            outcome = "failed" if known and not exc.uncertain else "unknown"
            reason = str(exc) if known else f"erro inesperado ({type(exc).__name__})"
            self._status = None
            await self._move(post.id, "sending", status=outcome)
            logger.error(f"❌ Post {post.id} do WhatsApp → {outcome}: {reason}")
            if outcome == "unknown":
                await self._notify(
                    f"⚠️ WhatsApp: não sei se o post #{post.id} ({post.product_name[:80]}) saiu no grupo "
                    f"{post.niche}. Confira; ele não será reenviado."
                )
            await self._count_error(reason, now)
            return 0
        await self._move(post.id, "sending", status="published", posted_at=now, wa_message_id=message_id or None)
        await wa_state.set_errors(0)
        logger.success(f"🟢 Post {post.id} enviado ao grupo do WhatsApp ({post.niche}): {post.product_name}")
        return 1

    # --- lote ---
    @staticmethod
    def _line(post: ScheduledPost) -> str:
        """Linha do item no lote, gravada quando o item nasceu (item sem linha nunca entra em lote)."""
        return post.wa_line

    async def _send_batch(self, posts: list[ScheduledPost], now: datetime) -> int:
        """Até N itens numa mensagem de texto. Todos são reivindicados ANTES do envio (nunca reenvia)."""
        if self._stop.is_set():
            return 0
        claimed: list[ScheduledPost] = []
        batch_id: int | None = None
        for post in posts:
            if await self._move(post.id, "pending", status="sending", sending_at=now, wa_batch_id=batch_id or post.id):
                batch_id = batch_id or post.id
                claimed.append(post)
        if not claimed:
            return 0  # rejeitados ou expirados neste instante
        await self._type(claimed[0])
        if self._stop.is_set() or await wa_state.get_kill() is not None:
            # Nada saiu ainda: os itens voltam para a fila.
            for post in claimed:
                await self._move(post.id, "sending", status="pending", sending_at=None, wa_batch_id=None)
            return 0
        lead = claimed[0]
        text = build_group_batch(
            group_label(lead.niche or ""), day_period(now, settings.timezone), settings.whatsapp_digest_footer,
            [self._line(p) for p in claimed],
        )
        ids = ", ".join(f"#{p.id}" for p in claimed)
        self._jitter = self._draw_jitter()
        try:
            message_id = await self.client.send_text(lead.channel_id, text)
        except Exception as exc:  # noqa: BLE001
            known = isinstance(exc, WahaError)
            outcome = "failed" if known and not exc.uncertain else "unknown"
            reason = str(exc) if known else f"erro inesperado ({type(exc).__name__})"
            self._status = None
            for post in claimed:
                await self._move(post.id, "sending", status=outcome)
            logger.error(f"❌ Lote {ids} do WhatsApp → {outcome}: {reason}")
            if outcome == "unknown":
                await self._notify(
                    f"⚠️ WhatsApp: não sei se o lote {ids} saiu no grupo {lead.niche}. "
                    "Confira; ele não será reenviado."
                )
            await self._count_error(reason, now)
            return 0
        for post in claimed:
            await self._move(post.id, "sending", status="published", posted_at=now, wa_message_id=message_id or None)
        await wa_state.set_errors(0)
        logger.success(f"🟢 Lote {ids} enviado ao grupo do WhatsApp ({lead.niche}): {len(claimed)} oferta(s)")
        return 1

    async def recover_interrupted(self) -> int:
        """Posts presos em ``sending`` (processo caiu no meio) viram ``unknown``, com aviso ao admin."""
        async with AsyncSession(engine) as session:
            ids = (await session.execute(
                select(ScheduledPost.id).where(*wa_state.IS_GROUP_POST, ScheduledPost.status == "sending")
            )).scalars().all()
            if not ids:
                return 0
            await session.execute(
                update(ScheduledPost).where(ScheduledPost.id.in_(ids)).values(status="unknown")
            )
            await session.commit()
        await self._notify(
            "⚠️ WhatsApp: o agente reiniciou durante o envio de " + ", ".join(f"#{i}" for i in ids)
            + ". Confira nos grupos; não será reenviado."
        )
        return len(ids)

    # --- laço ---
    @staticmethod
    async def _guard(step: Callable[[], Awaitable[int]]) -> None:
        """Um erro inesperado não derruba o laço."""
        try:
            await step()
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Erro no envio ao WhatsApp: {type(exc).__name__}: {exc}")

    async def run_loop(self) -> None:
        """Roda até ``request_stop``."""
        await self._guard(self.recover_interrupted)
        while not self._stop.is_set():
            await self._guard(self.process)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), settings.whatsapp_tick_seconds)

    def request_stop(self) -> None:
        self._stop.set()

    # --- comandos do admin ---
    async def cmd_off(self, arg: str) -> str:
        await wa_state.set_kill(arg.strip() or "desligado pelo admin", by="admin", notified=True)
        return "⛔ Envio aos grupos do WhatsApp DESLIGADO. Para religar: /wa_on."

    async def _fresh_status(self) -> str:
        self._status = None
        try:
            return await self._session_status(datetime.now(UTC))
        except WahaError as exc:
            return f"indisponível ({exc})"

    async def cmd_on(self, _: str) -> str:
        await wa_state.clear_kill()
        self._outage_at = None
        status = await self._fresh_status()
        if status != wa_state.WORKING:
            return (f"⚠️ Kill switch removido, mas a sessão está: {status}. "
                    "Enquanto não voltar a WORKING, o envio desliga de novo (docs/WHATSAPP.md).")
        return "✅ Envio aos grupos do WhatsApp LIGADO (sessão WORKING)."

    async def cmd_status(self, _: str, now: datetime | None = None) -> str:
        now = now or datetime.now(UTC)
        kill = await wa_state.get_kill()
        limits = wa_state.current_limits(now)
        sent = await wa_state.count_by_group(start_of_local_day(now, settings.timezone))
        warmup = "" if limits.warmup_day is None else f" (aquecimento, dia {limits.warmup_day})"
        lines = [
            f"⛔ WhatsApp desligado: {kill.reason}" if kill else "✅ WhatsApp ligado",
            f"Sessão: {await self._fresh_status()}",
            f"Limites de hoje{warmup}: {limits.per_group} por grupo, {limits.per_day} no total",
            f"Enviados hoje: {sum(sent.values())}/{limits.per_day}",
        ]
        names = group_names()
        # Grupo que saiu do WHATSAPP_GROUPS hoje ainda conta no total.
        for jid in [*names, *(j for j in sent if j not in names)]:
            lines.append(f"  {names.get(jid, jid)}: {sent.get(jid, 0)}/{limits.per_group}")
        lines.append(f"Fila pendente: {await wa_state.pending_count()}")
        return "\n".join(lines)
