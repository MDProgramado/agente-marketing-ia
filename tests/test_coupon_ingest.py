"""CouponIngestJob: inbox de JSON -> tabela ml_coupon. Pasta temporária, sem rede."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from core.coupon_ingest import CouponIngestJob, read_message
from models.db import MlCoupon
from tests.test_ml_coupons import POST_CASA_CONECTA, POST_DESCONTO_ECONOMIA, POST_TECH

# 20/12/2025 10:00 em São Paulo; o job roda alguns minutos depois.
POSTED = datetime(2025, 12, 20, 13, 0, tzinfo=UTC)
NOW = POSTED + timedelta(minutes=5)


def run(coro):
    return asyncio.run(coro)


POSTED_ISO = POSTED.isoformat()


def write(base, msg_id, text, date=POSTED_ISO, name=None):
    inbox = base / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    path = inbox / (name or f"{msg_id}.json")
    path.write_text(json.dumps({"msg_id": msg_id, "date": date, "text": text}, ensure_ascii=False), encoding="utf-8")
    return path


async def coupons():
    async with AsyncSession(engine) as session:
        return (await session.execute(select(MlCoupon).order_by(MlCoupon.id))).scalars().all()


class Admin:
    def __init__(self, fail=False):
        self.messages: list[str] = []
        self.fail = fail

    async def __call__(self, text):
        if self.fail:
            raise RuntimeError("telegram fora")
        self.messages.append(text)


def test_grava_cupons_e_move_para_processed(fresh_db, tmp_path):
    write(tmp_path, 10, POST_CASA_CONECTA)
    write(tmp_path, 11, POST_TECH)
    result = run(CouponIngestJob(tmp_path).run_once(NOW))

    assert (result.processed, result.failed) == (2, 0)
    rows = run(coupons())
    assert [r.code for r in rows] == ["CASAMELI", "CONECTAMELI", "TECHMELI"]
    assert result.new_coupon_ids == [r.id for r in rows]
    casa = rows[0]
    assert (casa.kind, casa.value, casa.min_purchase, casa.max_discount) == ("pct", 10.0, 199.0, 150.0)
    assert (casa.category, casa.scope, casa.link, casa.source_msg_id, casa.status) == (
        "Eletrodomésticos", "categoria", "https://bit.ly/3XiHFVh", 10, "ativo")
    # 23:59:59 de 20/12 em São Paulo = 02:59:59 de 21/12 UTC (guardado sem fuso no SQLite).
    assert casa.valid_until.replace(tzinfo=UTC) == datetime(2025, 12, 21, 2, 59, 59, tzinfo=UTC)
    assert list((tmp_path / "inbox").iterdir()) == []
    assert sorted(p.name for p in (tmp_path / "processed").iterdir()) == ["10.json", "11.json"]


def test_mesmo_cupom_de_novo_nao_duplica_e_completa_o_link(fresh_db, tmp_path):
    write(tmp_path, 20, "🎟️ TECHMELI 👉 R$250 OFF\nCompra mínima: R$2.299\nVálido somente hoje.")
    first = run(CouponIngestJob(tmp_path).run_once(NOW))
    assert len(first.new_coupon_ids) == 1
    assert run(coupons())[0].link is None

    write(tmp_path, 21, POST_TECH)  # mesmo código e mesma validade, agora com link
    second = run(CouponIngestJob(tmp_path).run_once(NOW))
    assert second.new_coupon_ids == []
    rows = run(coupons())
    assert len(rows) == 1
    assert rows[0].link == "https://bit.ly/4kOsYmy"
    assert rows[0].category == "Tecnologia"


def test_mesmo_codigo_com_outra_validade_e_outro_cupom(fresh_db, tmp_path):
    write(tmp_path, 30, POST_TECH)
    write(tmp_path, 31, POST_TECH, date=(POSTED + timedelta(days=1)).isoformat())
    result = run(CouponIngestJob(tmp_path).run_once(NOW))
    assert len(result.new_coupon_ids) == 2


@pytest.mark.parametrize(
    "content",
    [
        "{nao é json",
        json.dumps(["lista"]),
        json.dumps({"msg_id": "40", "date": POSTED.isoformat(), "text": "x"}),
        json.dumps({"msg_id": 40, "text": "x"}),
        json.dumps({"msg_id": 40, "date": "ontem", "text": "x"}),
        json.dumps({"msg_id": True, "date": POSTED.isoformat(), "text": "x"}),
    ],
)
def test_arquivo_invalido_vai_para_failed_e_nao_trava_os_outros(fresh_db, tmp_path, content):
    write(tmp_path, 41, POST_TECH)
    (tmp_path / "inbox" / "40.json").write_text(content, encoding="utf-8")

    result = run(CouponIngestJob(tmp_path).run_once(NOW))

    assert (result.processed, result.failed) == (1, 1)
    assert [p.name for p in (tmp_path / "failed").iterdir()] == ["40.json"]
    assert [p.name for p in (tmp_path / "processed").iterdir()] == ["41.json"]
    assert [c.code for c in run(coupons())] == ["TECHMELI"]


def test_cabecalho_que_nao_vira_cupom_avisa_o_admin_uma_vez(fresh_db, tmp_path):
    admin = Admin()
    write(tmp_path, 50, "🎟️ CUPOMNOVO 👉 <b>surpresa</b> amanhã\n🎟️ TECHMELI 👉 R$250 OFF")
    job = CouponIngestJob(tmp_path, notify=admin)

    run(job.run_once(NOW))
    run(job.run_once(NOW))  # o arquivo já saiu do inbox: sem segundo aviso

    assert len(admin.messages) == 1
    assert "Mensagem 50" in admin.messages[0]
    assert "CUPOMNOVO" in admin.messages[0] and "TECHMELI" not in admin.messages[0]
    assert "&lt;b&gt;" in admin.messages[0]  # texto do canal escapado (o bot usa HTML)
    assert [c.code for c in run(coupons())] == ["TECHMELI"]  # o cupom bom do post entra
    assert [p.name for p in (tmp_path / "processed").iterdir()] == ["50.json"]


def test_cupom_solto_no_texto_nao_avisa(fresh_db, tmp_path):
    admin = Admin()
    write(tmp_path, 55, "Ho-ho-ho 🎁🎟️ hoje tem live com CUPOM! 🎟️")
    result = run(CouponIngestJob(tmp_path, notify=admin).run_once(NOW))
    assert result.processed == 1 and admin.messages == [] and run(coupons()) == []


def test_post_mais_novo_atualiza_o_mesmo_codigo_e_validade(fresh_db, tmp_path):
    write(tmp_path, 56, "🎟️ VIPTECH 👉 12% OFF\nCompra mínima: R$1.499")
    write(tmp_path, 57, "🎟️ VIPTECH 👉 12% OFF\nCompra mínima: R$599")
    run(CouponIngestJob(tmp_path).run_once(NOW))
    [row] = run(coupons())
    assert (row.code, row.min_purchase) == ("VIPTECH", 599.0)


def test_post_sem_cupom_nao_avisa(fresh_db, tmp_path):
    admin = Admin()
    write(tmp_path, 60, "Bom dia, afiliados! ☀️")
    result = run(CouponIngestJob(tmp_path, notify=admin).run_once(NOW))
    assert result.processed == 1 and admin.messages == [] and run(coupons()) == []


def test_aviso_que_falha_nao_trava_a_ingestao(fresh_db, tmp_path):
    write(tmp_path, 70, "🎟️ CUPOMNOVO 👉 formato estranho")
    result = run(CouponIngestJob(tmp_path, notify=Admin(fail=True)).run_once(NOW))
    assert result.processed == 1


def test_marca_vencidos(fresh_db, tmp_path):
    write(tmp_path, 80, POST_DESCONTO_ECONOMIA)  # vale até 28/12 e 21/01
    write(tmp_path, 81, POST_TECH)  # só hoje (20/12)
    job = CouponIngestJob(tmp_path)
    run(job.run_once(NOW))
    assert {c.status for c in run(coupons())} == {"ativo"}

    later = datetime(2025, 12, 29, 12, 0, tzinfo=UTC)
    result = run(job.run_once(later))
    status = {c.code: c.status for c in run(coupons())}
    assert result.expired == 2
    assert status == {"DESCONTODOML22": "vencido", "SOECONOMIA25": "ativo", "TECHMELI": "vencido"}


def test_cupom_que_ja_chega_vencido_fica_vencido(fresh_db, tmp_path):
    write(tmp_path, 90, POST_TECH)
    run(CouponIngestJob(tmp_path).run_once(POSTED + timedelta(days=2)))
    assert run(coupons())[0].status == "vencido"


def test_data_sem_fuso_e_tratada_como_utc(tmp_path):
    path = write(tmp_path, 95, "x", date="2025-12-20T13:00:00")
    assert read_message(path)[1] == POSTED


def test_run_loop_chama_after_run_em_toda_rodada(fresh_db, tmp_path, monkeypatch):
    """Toda rodada chama o CouponJob: cupom que falhou é tentado sem precisar de cupom novo."""
    calls = []

    async def after_run(ids):
        calls.append(ids)

    async def stop(_):
        raise asyncio.CancelledError

    monkeypatch.setattr("core.coupon_ingest.asyncio.sleep", stop)
    write(tmp_path, 100, POST_TECH)
    job = CouponIngestJob(tmp_path, after_run=after_run)
    with pytest.raises(asyncio.CancelledError):
        run(job.run_loop())
    assert len(calls) == 1 and len(calls[0]) == 1

    with pytest.raises(asyncio.CancelledError):
        run(job.run_loop())  # inbox vazio: chama de novo, sem ids novos
    assert calls[1] == []


def test_banco_travado_deixa_o_arquivo_no_inbox(fresh_db, tmp_path, monkeypatch):
    from sqlalchemy.exc import OperationalError

    async def locked(*_args, **_kwargs):
        raise OperationalError("INSERT", {}, Exception("database is locked"))

    write(tmp_path, 110, POST_TECH)
    write(tmp_path, 111, POST_CASA_CONECTA)
    monkeypatch.setattr("core.coupon_ingest.upsert_coupons", locked)
    result = run(CouponIngestJob(tmp_path).run_once(NOW))

    assert (result.processed, result.failed, result.deferred) == (0, 0, 1)
    assert sorted(p.name for p in (tmp_path / "inbox").iterdir()) == ["110.json", "111.json"]
    assert list((tmp_path / "failed").iterdir()) == []

    monkeypatch.undo()
    result = run(CouponIngestJob(tmp_path).run_once(NOW))  # banco voltou: tudo entra
    assert result.processed == 2 and len(run(coupons())) == 3


def test_inbox_em_ordem_numerica_a_mensagem_mais_nova_vence(fresh_db, tmp_path):
    old = POST_TECH.replace("Tecnologia", "Antiga")
    write(tmp_path, 99, old)
    write(tmp_path, 100, POST_TECH)  # "100.json" < "99.json" em ordem de texto
    run(CouponIngestJob(tmp_path).run_once(NOW))
    [row] = run(coupons())
    assert row.category == "Tecnologia" and row.source_msg_id == 99
