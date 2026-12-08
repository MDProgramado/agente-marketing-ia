"""Saúde do agente: erros seguidos do marketplace e lista de problemas.

``problems()`` devolve frases curtas, só quando há algo errado ou que pede
ação do dono (lista vazia = tudo bem): falhas do agente e também canal pausado
há muito tempo, cupom vencendo, lote do WhatsApp parado, queda de pedidos
por nicho; com WHATSAPP_MODE=waha, o envio aos grupos parado; e, com
COUPONS_ENABLED, o coupon_reader parado ou mensagens de cupom que não deu para
ler. É usada pelo get_stats do MCP, por ``/api/problems`` no dashboard e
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
from core import wa_state
from models.db import AppState, ChannelPause, Coupon, ProductPerformance, ScheduledPost, WhatsAppBatch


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


# Contadores do Mercado Livre automático: a busca e a geração de link falham
# por motivos diferentes (a busca funciona até com a sessão do Chrome expirada),
# então cada uma tem o seu.
ML_SEARCH = "mercadolivre"
ML_LINK = "mercadolivre_link"
ML_SESSION_EXPIRED = "sessao_expirada"


async def record_marketplace_result(source: str, ok: bool, error: str = "", code: str | int | None = None) -> int:
    """Conta erros SEGUIDOS de busca no marketplace (zera no primeiro sucesso)."""
    async with AsyncSession(engine) as session:
        current = int(await _get(session, _key(source, "consecutive_errors")) or 0)
        current = 0 if ok else current + 1
        await _put(session, _key(source, "consecutive_errors"), str(current))
        if not ok:
            # Só o começo da mensagem: erros da API não carregam segredos, mas não precisamos do resto.
            await _put(session, _key(source, "last_error"), error[:160])
            await _put(session, _key(source, "last_code"), str(code or "")[:40])
        await session.commit()
    return current


async def marketplace_errors(source: str = "shopee") -> tuple[int, str]:
    async with AsyncSession(engine) as session:
        count = int(await _get(session, _key(source, "consecutive_errors")) or 0)
        last = await _get(session, _key(source, "last_error")) or ""
    return count, last


async def _last_code(source: str) -> str:
    async with AsyncSession(engine) as session:
        return await _get(session, _key(source, "last_code")) or ""


async def _ml_problems() -> list[str]:
    found: list[str] = []
    for source, what in ((ML_SEARCH, "na busca de ofertas"), (ML_LINK, "na geração de links")):
        errors, last = await marketplace_errors(source)
        if not errors:
            continue
        if await _last_code(source) == ML_SESSION_EXPIRED:
            found.append(
                "Mercado Livre: sessão do Chrome do ml_service expirou; links de afiliado não estão sendo "
                "gerados. Entre de novo na conta pelo VNC (docs/ML_SERVICE.md)."
            )
        elif errors >= settings.ml_error_alert_threshold:
            found.append(f"Mercado Livre: {errors} erros seguidos {what} (último: {last or 'n/d'}).")
    return found


# O coupon_reader grava o heartbeat a cada 60s enquanto conectado.
COUPON_READER_MAX_AGE_MINUTES = 15
COUPON_HEARTBEAT_NAME = "reader_heartbeat"


def coupon_problems(now: datetime) -> list[str]:
    """Cupons do ML: heartbeat do coupon_reader (só com COUPONS_ENABLED) e arquivos em failed/."""
    found: list[str] = []
    base = Path(settings.coupons_dir)
    if settings.coupons_enabled:
        beat = base / COUPON_HEARTBEAT_NAME
        if not beat.exists():
            found.append("Cupons do ML: o coupon_reader nunca gravou o heartbeat (ele está rodando? "
                         "docker compose --profile coupons up -d; docs/CUPONS.md).")
        else:
            age = now.timestamp() - beat.stat().st_mtime
            if age > COUPON_READER_MAX_AGE_MINUTES * 60:
                found.append(f"Cupons do ML: coupon_reader sem heartbeat há {int(age // 60)} min "
                             "(parado, sem rede ou sessão do Telegram encerrada? docs/CUPONS.md).")
    failed_dir = base / "failed"
    failed = sum(1 for _ in failed_dir.glob("*.json")) if failed_dir.is_dir() else 0
    if failed:
        found.append(f"Cupons do ML: {failed} mensagem(ns) do canal em failed/ (não deu para ler); "
                     "veja o log do agente e apague os arquivos depois de conferir (o leitor não os traz de volta).")
    return found


WHATSAPP_IDLE_HOURS = 24


async def whatsapp_problems(now: datetime) -> list[str]:
    """Grupos do WhatsApp (só com WHATSAPP_MODE=waha): kill switch, sessão caída ou fila parada.

    O status da sessão é o último visto pelo agente (só ele tem a chave do WAHA).
    """
    if settings.whatsapp_mode != "waha":
        return []
    found: list[str] = []
    kill = await wa_state.get_kill()
    if kill is not None:
        found.append(f"WhatsApp: envio aos grupos desligado ({kill.reason}). Resolva e mande /wa_on no bot.")
    status = await wa_state.last_session_status()
    if status not in (None, wa_state.WORKING):
        found.append(f"WhatsApp: sessão do WAHA em {status} (docs/WHATSAPP.md, \"Sessão caiu\").")
    if kill is None:
        pending = await wa_state.pending_count()
        since = await wa_state.idle_since() if pending else None
        if since is not None and now - since > timedelta(hours=WHATSAPP_IDLE_HOURS):
            found.append(f"WhatsApp: nenhum envio aos grupos há mais de {WHATSAPP_IDLE_HOURS}h, "
                         f"com {pending} post(s) na fila.")
    return found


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
    found.extend(await _ml_problems())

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

    found.extend(coupon_problems(now))
    found.extend(await whatsapp_problems(now))
    found.extend(await _attention(now))
    return found


def _utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _niche_of(channel_id: str) -> str:
    for niche, chat in settings.telegram_channels.items():
        if chat == channel_id:
            return niche
    return channel_id


async def _attention(now: datetime) -> list[str]:
    """Pontos que pedem ação do dono (não são falhas do agente)."""
    found: list[str] = []
    async with AsyncSession(engine) as session:
        # Canal pausado há muito tempo: pausa esquecida custa posts e vendas.
        pauses = (await session.execute(
            select(ChannelPause).where(
                ChannelPause.paused_until > now,
                ChannelPause.updated_at <= now - timedelta(hours=settings.health_pause_alert_hours),
            )
        )).scalars().all()
        for pause in pauses:
            found.append(
                f"Canal {_niche_of(pause.channel_id)} pausado há mais de {settings.health_pause_alert_hours}h "
                f"(até {_utc(pause.paused_until):%d/%m %H:%M} UTC). Retome com pause_channel 0 se foi esquecido."
            )

        # Cupom ativo vencendo: hora de renovar ou cadastrar outro.
        expiring = (await session.execute(
            select(Coupon).where(
                Coupon.status == "active",
                Coupon.valid_until > now,
                Coupon.valid_until <= now + timedelta(hours=24),
            ).order_by(Coupon.valid_until)
        )).scalars().all()
        for c in expiring:
            hours = int((_utc(c.valid_until) - now).total_seconds() // 3600)
            found.append(f"Cupom {c.code} ({c.source}) vence em {hours}h.")

        # Lote do WhatsApp entregue ao admin e ainda não postado.
        stuck = (await session.execute(
            select(WhatsAppBatch).where(
                WhatsAppBatch.status == "delivered_admin",
                WhatsAppBatch.delivered_at <= now - timedelta(hours=settings.health_batch_alert_hours),
            ).order_by(WhatsAppBatch.id)
        )).scalars().all()
        if stuck:
            ids = ", ".join(f"#{b.id}" for b in stuck[:5])
            found.append(f"{len(stuck)} lote(s) do WhatsApp esperando /feito há mais de "
                         f"{settings.health_batch_alert_hours}h ({ids}).")

        # Queda de pedidos por nicho: últimos 7 dias contra a média semanal das 4 anteriores.
        week = now - timedelta(days=7)
        base_start = now - timedelta(days=35)
        rows = (await session.execute(
            select(ProductPerformance.niche, ProductPerformance.posted_at, ProductPerformance.orders).where(
                ProductPerformance.posted_at >= base_start, ProductPerformance.niche.is_not(None),
            )
        )).all()
    recent: dict[str, int] = {}
    base: dict[str, int] = {}
    for niche, posted_at, orders in rows:
        target = recent if _utc(posted_at) >= week else base
        target[niche] = target.get(niche, 0) + int(orders or 0)
    for niche in sorted(base):
        avg = base[niche] / 4
        if avg >= settings.health_min_weekly_orders and recent.get(niche, 0) < avg * 0.5:
            found.append(
                f"Nicho {niche}: {recent.get(niche, 0)} pedido(s) nos últimos 7 dias, contra média de "
                f"{avg:.1f}/semana nas 4 anteriores."
            )
    return found
