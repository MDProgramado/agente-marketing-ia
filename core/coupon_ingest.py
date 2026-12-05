"""Ingestão dos cupons do canal oficial de afiliados do ML.

O serviço ``coupon_reader`` (container próprio, Telethon) grava cada mensagem
nova do canal em ``<COUPONS_DIR>/inbox/<msg_id>.json``::

    {"msg_id": 123, "date": "2026-12-04T13:00:00+00:00", "text": "🎟️ ..."}

Este job, no agente, a cada ``COUPON_POLL_MINUTES``:
  * lê os arquivos do inbox, faz o parse (``services.ml_coupons``) e grava os
    cupons em ``ml_coupon`` sem repetir (único por código + validade);
  * lê o inbox em ordem numérica de ``msg_id`` (a mensagem mais nova é a
    última a atualizar um cupom repetido);
  * move o arquivo para ``processed/`` ou, se não der para ler, ``failed/``.
    Erro transitório (banco travado, disco) deixa o arquivo no inbox e
    encerra a rodada: ele é lido de novo na próxima;
  * avisa o admin quando a mensagem tem linha com cara de cabeçalho de cupom
    (emoji + CÓDIGO + 👉/🚨) que não virou cupom (formato mudou?), uma vez
    por mensagem. 🎟️ solto no texto não gera aviso;
  * marca como ``vencido`` todo cupom com validade no passado;
  * chama ``after_run`` em TODA rodada (``CouponJob.run``): assim um cupom
    que falhou no ml_service é tentado de novo mesmo sem cupom novo no canal.

O agente nunca vê a sessão do Telegram; o reader nunca vê o banco.
"""
from __future__ import annotations

import asyncio
import html
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger
from sqlalchemy import update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine, settings
from models.db import MlCoupon
from services.ml_coupons import ParsedCoupon, parse_message

Notify = Callable[[str], Awaitable[None]]
AfterRun = Callable[[list[int]], Awaitable[object]]
PREVIEW_CHARS = 200
PREVIEW_LINES = 5


class InvalidMessageFile(ValueError):
    """Arquivo do inbox ilegível ou sem os campos msg_id/date/text."""


@dataclass
class IngestResult:
    processed: int = 0
    failed: int = 0
    new_coupon_ids: list[int] = field(default_factory=list)
    expired: int = 0
    deferred: int = 0  # ficou no inbox por erro transitório


def _inbox_order(path: Path) -> tuple[int, int, str]:
    """Ordem numérica do msg_id ("99" antes de "100"); nome não numérico vai por último."""
    return (0, int(path.stem), "") if path.stem.isdigit() else (1, 0, path.name)


def read_message(path: Path) -> tuple[int, datetime, str]:
    """Lê e valida um arquivo do inbox. ``date`` sem fuso é tratada como UTC."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidMessageFile(f"JSON ilegível: {type(exc).__name__}") from None
    if not isinstance(data, dict):
        raise InvalidMessageFile("o JSON não é um objeto")
    msg_id, date, text = data.get("msg_id"), data.get("date"), data.get("text")
    if isinstance(msg_id, bool) or not isinstance(msg_id, int):
        raise InvalidMessageFile("msg_id ausente ou não inteiro")
    if not isinstance(date, str) or not isinstance(text, str):
        raise InvalidMessageFile("date/text ausentes")
    try:
        posted_at = datetime.fromisoformat(date)
    except ValueError:
        raise InvalidMessageFile("date não é ISO 8601") from None
    if posted_at.tzinfo is None:
        posted_at = posted_at.replace(tzinfo=UTC)
    return msg_id, posted_at, text


async def upsert_coupons(coupons: list[ParsedCoupon], msg_id: int, now: datetime) -> list[int]:
    """Grava os cupons; devolve os ids dos que são NOVOS (código + validade inéditos)."""
    new_ids: list[int] = []
    async with AsyncSession(engine) as session:
        for c in coupons:
            valid_until = c.valid_until.astimezone(UTC)
            values = {
                "kind": c.kind,
                "value": float(c.value),
                "min_purchase": float(c.min_purchase),
                "max_discount": float(c.max_discount) if c.max_discount is not None else None,
                "category": c.category,
                "scope": c.scope,
                "status": "ativo" if valid_until > now else "vencido",
            }
            row = (await session.execute(
                select(MlCoupon).where(MlCoupon.code == c.code, MlCoupon.valid_until == valid_until)
            )).scalars().first()
            if row is None:
                row = MlCoupon(code=c.code, valid_until=valid_until, link=c.link, source_msg_id=msg_id,
                               created_at=now, **values)
                session.add(row)
                await session.flush()
                new_ids.append(int(row.id))
                continue
            # Repostado: atualiza os dados e só preenche o link se ainda não tinha.
            for name, value in values.items():
                setattr(row, name, value)
            if row.link is None and c.link:
                row.link = c.link
        await session.commit()
    return new_ids


async def expire_coupons(now: datetime) -> int:
    async with AsyncSession(engine) as session:
        result = await session.execute(
            update(MlCoupon)
            .where(MlCoupon.status == "ativo", MlCoupon.valid_until <= now.astimezone(UTC))
            .values(status="vencido")
        )
        await session.commit()
    return result.rowcount or 0


class CouponIngestJob:
    def __init__(
        self,
        base_dir: str | Path | None = None,
        notify: Notify | None = None,
        after_run: AfterRun | None = None,
    ) -> None:
        self.base = Path(base_dir or settings.coupons_dir)
        self.inbox = self.base / "inbox"
        self.processed = self.base / "processed"
        self.failed = self.base / "failed"
        self.notify = notify
        self.after_run = after_run

    def _ensure_dirs(self) -> None:
        for folder in (self.inbox, self.processed, self.failed):
            folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _move(path: Path, folder: Path) -> None:
        os.replace(path, folder / path.name)

    async def _warn_admin(self, msg_id: int, lines: list[str]) -> None:
        if self.notify is None:
            return
        shown = "\n".join(html.escape(line[:PREVIEW_CHARS], quote=False) for line in lines[:PREVIEW_LINES])
        await self.notify(
            f"⚠️ Mensagem {msg_id} do canal de cupons: {len(lines)} linha(s) com cara de cupom "
            f"não viraram cupom (o formato mudou?):\n{shown}"
        )

    async def run_once(self, now: datetime | None = None) -> IngestResult:
        now = now or datetime.now(UTC)
        self._ensure_dirs()
        result = IngestResult()
        for path in sorted(self.inbox.glob("*.json"), key=_inbox_order):
            try:
                msg_id, posted_at, text = read_message(path)
                parsed = parse_message(text, posted_at)
                coupons = parsed.coupons
                new_ids = await upsert_coupons(coupons, msg_id, now)
            except InvalidMessageFile as exc:
                logger.error(f"Cupons: {path.name} ilegível ({exc}); movido para failed/")
                self._move(path, self.failed)
                result.failed += 1
                continue
            except (OperationalError, OSError) as exc:
                # Banco travado/disco: não é culpa do arquivo. Fica no inbox e a
                # rodada para aqui (os seguintes esperariam pelo mesmo motivo).
                logger.warning(f"Cupons: {path.name} fica no inbox ({type(exc).__name__}); "
                               "tento de novo na próxima rodada")
                result.deferred += 1
                break
            except Exception as exc:  # noqa: BLE001 - um arquivo ruim não trava o inbox
                logger.error(f"Cupons: erro ao processar {path.name}: {type(exc).__name__}: {exc}")
                self._move(path, self.failed)
                result.failed += 1
                continue
            if parsed.suspicious:
                # O arquivo sai do inbox logo abaixo: o aviso não se repete.
                try:
                    await self._warn_admin(msg_id, parsed.suspicious)
                except Exception as exc:  # noqa: BLE001 - aviso não pode travar a ingestão
                    logger.warning(f"Cupons: aviso ao admin falhou: {exc}")
            self._move(path, self.processed)
            result.processed += 1
            result.new_coupon_ids.extend(new_ids)
            if new_ids:
                logger.info(f"🎟️ {len(new_ids)} cupom(ns) novo(s) da mensagem {msg_id}")
        result.expired = await expire_coupons(now)
        return result

    async def run_loop(self) -> None:
        while True:
            try:
                result = await self.run_once()
                if self.after_run is not None:
                    await self.after_run(result.new_coupon_ids)
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Erro na ingestão de cupons: {exc}")
            await asyncio.sleep(settings.coupon_poll_minutes * 60)
