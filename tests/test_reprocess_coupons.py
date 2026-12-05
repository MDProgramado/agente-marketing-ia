"""scripts/reprocess_coupons.py: devolve ao inbox as mensagens com cupom que não geraram registro. Sem rede."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from core.coupon_ingest import CouponIngestJob
from models.db import MlCoupon, NicheCache
from scripts import reprocess_coupons

POSTED = datetime(2026, 11, 24, 13, 1, tzinfo=UTC)
COUPON = "🧴 SKINCARE30 👉 30% OFF\nCompras acima de R$299,90\nVálido somente hoje"


def run(coro):
    return asyncio.run(coro)


def put(base, folder, msg_id, text, raw=None):
    path = base / folder / f"{msg_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = raw if raw is not None else json.dumps(
        {"msg_id": msg_id, "date": POSTED.isoformat(), "text": text}, ensure_ascii=False)
    path.write_text(content, encoding="utf-8")
    return path


async def add_row(msg_id):
    async with AsyncSession(engine) as session:
        session.add(MlCoupon(code=f"JA{msg_id}", kind="pct", value=10.0, min_purchase=0.0,
                             valid_until=POSTED + timedelta(days=1), source_msg_id=msg_id, status="ativo"))
        await session.commit()


async def rows():
    async with AsyncSession(engine) as session:
        return (await session.execute(select(MlCoupon).order_by(MlCoupon.id))).scalars().all()


async def add_niche_cache(item_id: str) -> None:
    async with AsyncSession(engine) as session:
        session.add(NicheCache(item_id=item_id, niche="pet", expires_at=POSTED + timedelta(days=30)))
        await session.commit()


async def niche_cache_items() -> list[str]:
    async with AsyncSession(engine) as session:
        return [r.item_id for r in (await session.execute(select(NicheCache))).scalars().all()]


def names(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def scenario(base):
    put(base, "processed", 10, COUPON)  # cupom que o parser antigo não lia -> volta
    put(base, "processed", 11, "🎟️ JA11 👉 10% OFF")  # já gerou registro -> fica
    put(base, "processed", 12, "Ho-ho-ho 🎁🎟️ hoje tem live com CUPOM! 🎟️")  # sem cabeçalho -> fica
    put(base, "failed", 13, COUPON.replace("SKINCARE30", "MELIREDKEN"))  # em failed/ -> volta
    put(base, "failed", 14, "", raw="{nao é json")  # ilegível -> fica
    put(base, "processed", 15, COUPON)  # já tem um igual no inbox -> conflito
    put(base, "inbox", 15, COUPON)
    put(base, "processed", 16, "🎟️ CUPOMNOVO 👉 frete grátis")  # parser atual ainda não lê -> fica
    run(add_row(11))


def test_dry_run_so_lista(fresh_db, tmp_path):
    scenario(tmp_path)
    result = run(reprocess_coupons.reprocess(tmp_path, dry_run=True))
    assert [(p.parent.name, p.name) for p in result.move] == [("processed", "10.json"), ("failed", "13.json")]
    assert [p.name for p in result.unreadable] == ["14.json"]
    assert [p.name for p in result.conflict] == ["15.json"]
    assert [p.name for p in result.not_parsed] == ["16.json"]
    assert names(tmp_path / "inbox") == ["15.json"]  # nada mudou
    assert names(tmp_path / "processed") == ["10.json", "11.json", "12.json", "15.json", "16.json"]


def test_move_e_a_ingestao_grava_os_cupons(fresh_db, tmp_path):
    scenario(tmp_path)
    run(reprocess_coupons.reprocess(tmp_path))
    assert names(tmp_path / "inbox") == ["10.json", "13.json", "15.json"]
    assert names(tmp_path / "processed") == ["11.json", "12.json", "15.json", "16.json"]
    assert names(tmp_path / "failed") == ["14.json"]

    run(CouponIngestJob(tmp_path).run_once(POSTED + timedelta(minutes=5)))
    codes = {r.code: r for r in run(rows())}
    assert {"SKINCARE30", "MELIREDKEN"} <= set(codes)
    assert codes["SKINCARE30"].source_msg_id == 10 and codes["SKINCARE30"].min_purchase == 299.90

    # Rodar de novo não acha mais nada: 10 e 13 têm registro; a 15 repete o
    # cupom que a 10 gravou (mesmo código e validade).
    assert run(reprocess_coupons.reprocess(tmp_path, dry_run=True)).move == []


def test_cupom_vencido_volta_como_vencido_sem_post(fresh_db, tmp_path):
    put(tmp_path, "processed", 20, COUPON)  # "somente hoje" de 24/11
    run(reprocess_coupons.reprocess(tmp_path))
    run(CouponIngestJob(tmp_path).run_once(POSTED + timedelta(days=10)))
    [row] = run(rows())
    assert (row.code, row.status) == ("SKINCARE30", "vencido")


def test_main_imprime_a_lista(fresh_db, tmp_path, capsys):
    scenario(tmp_path)
    assert reprocess_coupons.main(["--dry-run", "--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Voltariam para o inbox: 2 mensagem(ns)" in out
    assert "processed/10.json" in out and "failed/13.json" in out
    assert "JSON ilegível (ficam onde estão): 1" in out
    assert "parser atual ainda não lê (ficam): 1" in out
    assert names(tmp_path / "inbox") == ["15.json"]


def test_limpar_cache_nicho_com_yes(fresh_db, capsys):
    run(add_niche_cache("MLB1"))
    run(add_niche_cache("MLB2"))
    assert reprocess_coupons.main(["--limpar-cache-nicho", "--yes"]) == 0
    assert "Cache de nicho apagado: 2 linha(s)." in capsys.readouterr().out
    assert run(niche_cache_items()) == []


def test_limpar_cache_nicho_sem_confirmacao_nao_apaga(fresh_db, capsys, monkeypatch):
    run(add_niche_cache("MLB1"))
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    assert reprocess_coupons.main(["--limpar-cache-nicho"]) == 0
    assert "Nada apagado." in capsys.readouterr().out
    assert run(niche_cache_items()) == ["MLB1"]
