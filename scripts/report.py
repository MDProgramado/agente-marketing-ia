"""Relatório por nicho em JSON, SÓ LEITURA, para o cron do Hermes resumir.

O script calcula tudo; o LLM do cron só resume o JSON (não recebe nenhuma
ferramenta, então não consegue agir). O banco é aberto em modo somente
leitura (``mode=ro``): nada aqui altera o agente.

Para cada nicho, no período e no período anterior de mesmo tamanho:
publicados no Telegram, pedidos, comissão concluída/pendente, comissão por
post, 3 produtos que mais venderam e os horários (locais) dos posts que
venderam. Também lotes do WhatsApp postados.

Com ``--skip-if-empty``, um período sem posts e sem pedidos termina com
``{"wakeAgent": false}`` na última linha: o cron do Hermes não chama o LLM
(custo zero).

Uso:
    python scripts/report.py --days 1            # diário
    python scripts/report.py --days 7            # semanal
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy.engine import make_url  # noqa: E402

from config.settings import settings  # noqa: E402

NAME_MAX = 60


def _db_path(database_url: str) -> Path:
    url = make_url(database_url)
    if not url.drivername.startswith("sqlite") or not url.database:
        raise SystemExit("report.py só lê o SQLite do agente (DATABASE_URL sqlite)")
    return Path(url.database)


def connect_readonly(database_url: str | None = None) -> sqlite3.Connection:
    """Conexão SQLite somente leitura (qualquer escrita falha)."""
    path = _db_path(database_url or settings.database_url).resolve()
    if not path.exists():
        raise SystemExit(f"banco não encontrado: {path.name}")
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def _ts(dt: datetime) -> str:
    """Formato em que o SQLModel grava datas no SQLite (UTC, sem fuso)."""
    return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")


def _parse(value: str) -> datetime:
    dt = datetime.fromisoformat(str(value))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _period(conn: sqlite3.Connection, start: datetime, end: datetime, tz: ZoneInfo) -> dict:
    niches: dict[str, dict] = defaultdict(lambda: {
        "publicados": 0, "pedidos": 0, "comissao_concluida": 0.0, "comissao_pendente": 0.0,
        "_produtos": defaultdict(lambda: [0, 0.0]), "_horas": defaultdict(lambda: [0, 0]),
    })
    for niche, posted_at in conn.execute(
        "SELECT niche, posted_at FROM scheduled_posts WHERE status = 'published' AND destination = 'telegram'"
        " AND posted_at >= ? AND posted_at < ?", (_ts(start), _ts(end)),
    ):
        n = niches[niche or "sem_nicho"]
        n["publicados"] += 1
        n["_horas"][_parse(posted_at).astimezone(tz).hour][0] += 1
    for niche, name, posted_at, orders, done, pending in conn.execute(
        "SELECT niche, product_name, posted_at, orders, commission_earned, commission_pending"
        " FROM product_performance WHERE posted_at >= ? AND posted_at < ?", (_ts(start), _ts(end)),
    ):
        n = niches[niche or "sem_nicho"]
        n["pedidos"] += int(orders or 0)
        n["comissao_concluida"] += float(done or 0)
        n["comissao_pendente"] += float(pending or 0)
        product = n["_produtos"][(name or "")[:NAME_MAX]]
        product[0] += int(orders or 0)
        product[1] += float(done or 0) + float(pending or 0)
        if orders:
            n["_horas"][_parse(posted_at).astimezone(tz).hour][1] += int(orders)
    return niches


def _finish(raw: dict) -> dict:
    out = {k: v for k, v in raw.items() if not k.startswith("_")}
    out["comissao_concluida"] = round(out["comissao_concluida"], 2)
    out["comissao_pendente"] = round(out["comissao_pendente"], 2)
    total = out["comissao_concluida"] + out["comissao_pendente"]
    out["comissao_por_post"] = round(total / out["publicados"], 2) if out["publicados"] else None
    top = sorted(raw["_produtos"].items(), key=lambda kv: (kv[1][0], kv[1][1]), reverse=True)
    out["top_produtos"] = [
        {"nome": name, "pedidos": o, "comissao": round(c, 2)} for name, (o, c) in top[:3] if o or c
    ]
    hours = sorted(raw["_horas"].items(), key=lambda kv: (kv[1][1], kv[1][0]), reverse=True)
    out["horas_que_venderam"] = [{"hora_local": h, "posts": p, "pedidos": o} for h, (p, o) in hours[:3] if o]
    return out


def build_report(conn: sqlite3.Connection, days: int, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    tz = ZoneInfo(settings.timezone)
    start, prev_start = now - timedelta(days=days), now - timedelta(days=2 * days)
    current, previous = _period(conn, start, now, tz), _period(conn, prev_start, start, tz)
    niches = []
    for niche in sorted(set(current) | set(previous)):
        item = {"nicho": niche, **_finish(current[niche])}
        before = _finish(previous[niche])
        item["anterior"] = {k: before[k] for k in ("publicados", "pedidos", "comissao_concluida",
                                                     "comissao_pendente", "comissao_por_post")}
        niches.append(item)
    niches.sort(key=lambda n: (n["comissao_concluida"] + n["comissao_pendente"], n["pedidos"]), reverse=True)

    def total(key: str, prev: bool = False) -> float:
        return round(sum((n["anterior"] if prev else n)[key] for n in niches), 2)

    wa_posted = conn.execute(
        "SELECT COUNT(*) FROM whatsapp_batch WHERE status = 'posted' AND posted_at >= ? AND posted_at < ?",
        (_ts(start), _ts(now)),
    ).fetchone()[0]
    return {
        "periodo": {"dias": days, "fim_local": now.astimezone(tz).strftime("%d/%m/%Y %H:%M"),
                    "fuso": settings.timezone},
        "total": {k: total(k) for k in ("publicados", "pedidos", "comissao_concluida", "comissao_pendente")},
        "total_anterior": {k: total(k, prev=True)
                           for k in ("publicados", "pedidos", "comissao_concluida", "comissao_pendente")},
        "whatsapp_lotes_postados": wa_posted,
        "nichos": niches,
        "obs": "pedidos e comissão vêm do conversionReport (atualizado a cada 6 h); "
               "comissão pendente pode ser cancelada. Mercado Livre não entra (sem API).",
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Relatório por nicho (JSON, só leitura)")
    parser.add_argument("--days", type=int, default=1, choices=range(1, 91), metavar="1-90")
    parser.add_argument("--skip-if-empty", action="store_true",
                        help='sem posts nem pedidos: última linha {"wakeAgent": false}')
    args = parser.parse_args(argv)
    with connect_readonly() as conn:
        report = build_report(conn, args.days)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.skip_if_empty and not report["total"]["publicados"] and not report["total"]["pedidos"]:
        print(json.dumps({"wakeAgent": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
