"""WhatsAppUnofficialSink: ponte para o serviço isolado ``whatsapp_sender`` (Baileys).

DESLIGADO por padrão (WHATSAPP_AUTO=false). Envio não oficial viola os termos
do WhatsApp e pode banir o número: use um número dedicado.

O agente nunca fala com o WhatsApp. Ele só troca arquivos com o serviço no
volume compartilhado WA_DIR (ver ``whatsapp_sender/src/files.js``):

  * exporta para ``outbox/`` apenas lotes JÁ FECHADOS pelo digest e entregues
    ao admin (``delivered_admin``), um arquivo por lote, uma única vez;
  * lê ``results/`` (sent/failed/unknown); lote enviado vira ``posted``;
  * repassa ``alerts/`` ao admin pelo Telegram (o serviço não tem o token);
  * kill switch: arquivo ``KILL``. Com ele presente nada é exportado e o
    serviço não envia. ``/wa_off`` cria, ``/wa_on`` remove, ``/wa_status`` mostra.
Janela de horário, limite diário e intervalo mínimo são aplicados pelo serviço.
"""
from __future__ import annotations

import html
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import WhatsAppBatch
from services.sinks.base import Sink
from services.sinks.whatsapp_queue import mark_batch_posted
from services.telegram import TelegramError, TelegramService

MAX_ALERT_ATTEMPTS = 3  # alerta que não chega ao admin depois disso é descartado (com log)


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class WhatsAppUnofficialSink(Sink):
    name = "whatsapp_unofficial"

    def __init__(self, telegram: TelegramService, wa_dir: str | None = None, admin_chat_id: str | None = None):
        self.telegram = telegram
        self.admin_chat_id = admin_chat_id or settings.admin_chat_id
        self.base = Path(wa_dir or settings.wa_dir)
        self.outbox = self.base / "outbox"
        self.results = self.base / "results"
        self.alerts = self.base / "alerts"
        self.kill_file = self.base / "KILL"
        self._alert_failures: dict[str, int] = {}
        for p in (self.outbox, self.results, self.alerts):
            p.mkdir(parents=True, exist_ok=True)

    # --- kill switch ---
    @property
    def killed(self) -> bool:
        return self.kill_file.exists()

    def kill(self, reason: str, by: str = "admin") -> None:
        _write_json_atomic(self.kill_file, {"reason": reason[:200], "at": datetime.now(UTC).isoformat(), "by": by})

    def unkill(self) -> bool:
        existed = self.kill_file.exists()
        self.kill_file.unlink(missing_ok=True)
        return existed

    def kill_reason(self) -> str:
        try:
            return json.loads(self.kill_file.read_text(encoding="utf-8")).get("reason", "")
        except (OSError, ValueError):
            return ""

    # --- 1. exportar ---
    async def send(self, batch: WhatsAppBatch) -> int | None:  # type: ignore[override]
        """Exporta UM lote fechado para o outbox do serviço (uma vez só)."""
        if self.killed:
            return None
        if batch.status != "delivered_admin" or batch.auto_status is not None:
            return None
        _write_json_atomic(self.outbox / f"{batch.id}.json", {
            "batch_id": batch.id,
            "niche": batch.niche,
            "text": batch.text,
            "created_at": batch.created_at.isoformat() if batch.created_at else None,
        })
        async with AsyncSession(engine) as session:
            await session.execute(
                update(WhatsAppBatch).where(WhatsAppBatch.id == batch.id).values(auto_status="queued")
            )
            await session.commit()
        logger.info(f"🤖 Lote #{batch.id} exportado para o envio automático do WhatsApp")
        return batch.id

    async def export_ready(self) -> list[int]:
        if self.killed:
            return []
        async with AsyncSession(engine, expire_on_commit=False) as session:
            batches = (await session.execute(
                select(WhatsAppBatch)
                .where(WhatsAppBatch.status == "delivered_admin", WhatsAppBatch.auto_status.is_(None))
                .order_by(WhatsAppBatch.id)
            )).scalars().all()
        exported = []
        for batch in batches:
            if await self.send(batch):
                exported.append(batch.id)
        return exported

    # --- 2. resultados ---
    async def ingest_results(self, now: datetime | None = None) -> dict[int, str]:
        now = now or datetime.now(UTC)
        seen: dict[int, str] = {}
        for path in sorted(self.results.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                batch_id, status = int(data["batch_id"]), str(data["status"])
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning(f"Resultado do WhatsApp ilegível: {path.name}")
                path.unlink(missing_ok=True)
                continue
            if status not in {"sent", "failed", "unknown"}:
                status = "unknown"
            values = {"auto_status": status}
            if status == "sent":
                values["auto_sent_at"] = now
            async with AsyncSession(engine) as session:
                await session.execute(update(WhatsAppBatch).where(WhatsAppBatch.id == batch_id).values(**values))
                await session.commit()
            if status == "sent":
                await mark_batch_posted(batch_id, now)
            elif status in {"failed", "unknown"}:
                await self._notify(f"⚠️ Lote #{batch_id}: envio automático {status}. Poste manualmente se precisar.")
            path.unlink(missing_ok=True)
            seen[batch_id] = status
        return seen

    # --- 3. alertas ---
    async def forward_alerts(self) -> int:
        count = 0
        for path in sorted(self.alerts.glob("*.json")):
            try:
                message = str(json.loads(path.read_text(encoding="utf-8")).get("message", ""))[:500]
            except (OSError, ValueError):
                message = "alerta ilegível do serviço do WhatsApp"
            if await self._notify(f"🚨 WhatsApp automático: {message}"):
                path.unlink(missing_ok=True)
                count += 1
                continue
            # Não fica preso reenviando para sempre: desiste depois de N falhas.
            fails = self._alert_failures.get(path.name, 0) + 1
            self._alert_failures[path.name] = fails
            if fails >= MAX_ALERT_ATTEMPTS:
                logger.error(f"Alerta do WhatsApp descartado após {fails} falhas: {message}")
                path.unlink(missing_ok=True)
                self._alert_failures.pop(path.name, None)
        return count

    async def _notify(self, text: str) -> bool:
        if not self.admin_chat_id:
            logger.warning(f"Alerta do WhatsApp sem ADMIN_CHAT_ID: {text}")
            return True
        try:
            await self.telegram.send_message(self.admin_chat_id, html.escape(text, quote=False))
            return True
        except TelegramError as exc:
            logger.error(f"Falha ao avisar o admin: {exc}")
            return False

    async def process(self, now: datetime | None = None) -> None:
        await self.ingest_results(now)
        await self.forward_alerts()
        await self.export_ready()

    # --- comandos do admin ---
    async def cmd_off(self, arg: str) -> str:
        self.kill(arg.strip() or "desligado pelo admin")
        return "⛔ Envio automático do WhatsApp DESLIGADO (kill switch ativo)."

    async def cmd_on(self, _: str) -> str:
        if not settings.whatsapp_auto:
            return "WHATSAPP_AUTO=false no .env: o envio automático continua desligado."
        self.unkill()
        return "✅ Kill switch removido. O serviço volta a conectar na próxima rodada."

    async def cmd_status(self, _: str) -> str:
        pending = len(list(self.outbox.glob("*.json")))
        if self.killed:
            return f"⛔ Desligado: {self.kill_reason() or 'sem motivo'}. Lotes no outbox: {pending}."
        return f"✅ Ligado (WHATSAPP_AUTO={settings.whatsapp_auto}). Lotes no outbox: {pending}."
