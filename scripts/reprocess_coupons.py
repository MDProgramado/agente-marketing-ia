"""Reprocessa mensagens do canal de cupons que não geraram nenhum cupom.

Depois de uma mudança no parser (services/ml_coupons.py), mensagens antigas
que ele não entendia ficaram em ``processed/`` (lidas, sem cupom) ou em
``failed/``. Este script devolve para ``inbox/`` as que:
  * têm pelo menos uma linha com cara de cabeçalho de cupom
    (emoji + CÓDIGO + 👉/🚨);
  * não têm nenhum registro em ``ml_coupon`` com ``source_msg_id`` igual ao
    ``msg_id`` delas;
  * rendem cupom com o parser ATUAL e pelo menos um desses cupons (código +
    validade) ainda não está no banco. Assim não voltam ao inbox, a cada
    execução, as mensagens que repetem um cupom já gravado por outra
    mensagem, nem as que o parser ainda não entende (estas são listadas à
    parte: o aviso ao admin já saiu uma vez).
O agente as lê de novo na próxima rodada da ingestão. Cupom já vencido é
gravado como ``vencido`` e não gera post.

Arquivo de ``failed/`` que nem é JSON legível fica onde está (é listado).

Também apaga o cache de classificação de nicho (``niche_cache``), para os
produtos serem perguntados de novo ao LLM depois de um ajuste na
classificação (``--limpar-cache-nicho``; confirmação por ``--yes``).

Uso (na pasta do projeto, com acesso ao banco):
    python scripts/reprocess_coupons.py [--dry-run] [--dir data/coupons]
    python scripts/reprocess_coupons.py --limpar-cache-nicho --yes
No Docker:
    docker compose exec agent python scripts/reprocess_coupons.py --dry-run
    docker compose exec agent python scripts/reprocess_coupons.py --limpar-cache-nicho --yes
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datetime import UTC, datetime  # noqa: E402

from sqlalchemy import delete, func  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlmodel import select  # noqa: E402

from config.settings import engine, settings  # noqa: E402
from core.coupon_ingest import InvalidMessageFile, read_message  # noqa: E402
from models.db import MlCoupon, NicheCache  # noqa: E402
from services.ml_coupons import has_coupon_header, parse_coupons  # noqa: E402

SOURCES = ("processed", "failed")


@dataclass
class Plan:
    move: list[Path] = field(default_factory=list)  # voltam para o inbox
    unreadable: list[Path] = field(default_factory=list)  # JSON ilegível: ficam
    conflict: list[Path] = field(default_factory=list)  # já há arquivo igual no inbox
    not_parsed: list[Path] = field(default_factory=list)  # parser atual ainda não lê: ficam


def _utc_naive(dt: datetime) -> datetime:
    return dt.astimezone(UTC).replace(tzinfo=None) if dt.tzinfo else dt


async def _known() -> tuple[set[int], set[tuple[str, datetime]]]:
    """msg_id que já geraram registro e as chaves (código, validade) já gravadas."""
    async with AsyncSession(engine) as session:
        rows = (await session.execute(
            select(MlCoupon.source_msg_id, MlCoupon.code, MlCoupon.valid_until)
        )).all()
    return ({int(m) for m, _, _ in rows if m is not None},
            {(code, _utc_naive(valid_until)) for _, code, valid_until in rows})


async def plan(base: Path) -> Plan:
    known_ids, known_keys = await _known()
    result = Plan()
    inbox = base / "inbox"
    for source in SOURCES:
        folder = base / source
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            try:
                msg_id, posted_at, text = read_message(path)
            except InvalidMessageFile:
                result.unreadable.append(path)
                continue
            if msg_id in known_ids or not has_coupon_header(text):
                continue
            coupons = parse_coupons(text, posted_at)
            if not coupons:
                result.not_parsed.append(path)
                continue
            if all((c.code, _utc_naive(c.valid_until)) in known_keys for c in coupons):
                continue  # repete cupons já gravados por outra mensagem
            if (inbox / path.name).exists():
                result.conflict.append(path)
            else:
                result.move.append(path)
    return result


async def reprocess(base: Path, dry_run: bool = False) -> Plan:
    result = await plan(base)
    if not dry_run and result.move:
        (base / "inbox").mkdir(parents=True, exist_ok=True)
        for path in result.move:
            os.replace(path, base / "inbox" / path.name)
    return result


async def limpar_cache_nicho() -> int:
    """Apaga todas as linhas de ``niche_cache``. Devolve quantas foram removidas."""
    async with AsyncSession(engine) as session:
        total = (await session.execute(select(func.count()).select_from(NicheCache))).scalar() or 0
        await session.execute(delete(NicheCache))
        await session.commit()
    return int(total)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="só lista, não move nada")
    parser.add_argument("--dir", default=settings.coupons_dir, help="pasta dos cupons (padrão: COUPONS_DIR)")
    parser.add_argument("--limpar-cache-nicho", action="store_true",
                        help="apaga o cache de nicho (niche_cache) e sai")
    parser.add_argument("--yes", action="store_true", help="não pede confirmação")
    args = parser.parse_args(argv)
    if args.limpar_cache_nicho:
        if not args.yes:
            resposta = input("Apagar TODAS as linhas de niche_cache? [s/N] ").strip().lower()
            if resposta not in ("s", "sim", "y", "yes"):
                print("Nada apagado.")
                return 0
        removidas = asyncio.run(limpar_cache_nicho())
        print(f"Cache de nicho apagado: {removidas} linha(s).")
        return 0
    base = Path(args.dir)
    result = asyncio.run(reprocess(base, dry_run=args.dry_run))
    verb = "Voltariam" if args.dry_run else "Voltaram"
    print(f"{verb} para o inbox: {len(result.move)} mensagem(ns)")
    for path in result.move:
        print(f"  {path.parent.name}/{path.name}")
    if result.conflict:
        print(f"Já estão no inbox (ignoradas): {len(result.conflict)}")
        for path in result.conflict:
            print(f"  {path.parent.name}/{path.name}")
    if result.not_parsed:
        print(f"Com cara de cupom, mas o parser atual ainda não lê (ficam): {len(result.not_parsed)}")
        for path in result.not_parsed:
            print(f"  {path.parent.name}/{path.name}")
    if result.unreadable:
        print(f"JSON ilegível (ficam onde estão): {len(result.unreadable)}")
        for path in result.unreadable:
            print(f"  {path.parent.name}/{path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
