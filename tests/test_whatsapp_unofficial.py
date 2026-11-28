"""Ponte com o serviço não oficial (só arquivos e mocks; nenhum WhatsApp real)."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
import services.sinks.whatsapp_unofficial as wu
from config.settings import engine
from core.admin_bot import AdminBot
from models.db import WhatsAppBatch
from services.sinks.base import Sink
from services.sinks.whatsapp_unofficial import WhatsAppUnofficialSink
from tests.test_whatsapp_queue import ADMIN, FakeTelegram, _update

NOW = datetime(2026, 11, 28, 16, 0, tzinfo=UTC)


def run(coro):
    return asyncio.run(coro)


async def _batch(status="delivered_admin", **kw):
    async with AsyncSession(engine) as s:
        b = WhatsAppBatch(niche="pet", slot=f"s{status}{kw}", status=status, text="*lote* 👉 https://s.shopee.com.br/x",
                          item_count=1, created_at=NOW, **kw)
        s.add(b)
        await s.commit()
        await s.refresh(b)
        return b.id


async def _get(batch_id):
    async with AsyncSession(engine) as s:
        return await s.get(WhatsAppBatch, batch_id)


@pytest.fixture
def sink(tmp_path):
    return WhatsAppUnofficialSink(FakeTelegram(), wa_dir=str(tmp_path / "wa"), admin_chat_id=ADMIN)


def test_e_um_sink(sink):
    assert isinstance(sink, Sink)


def test_exporta_so_lotes_fechados_e_entregues_uma_vez(fresh_db, sink):
    ready = run(_batch("delivered_admin"))
    run(_batch("closed"))  # ainda não entregue ao admin
    run(_batch("posted"))  # admin já postou à mão
    assert run(sink.export_ready()) == [ready]
    data = json.loads((sink.outbox / f"{ready}.json").read_text(encoding="utf-8"))
    assert data["batch_id"] == ready and data["text"].startswith("*lote*")
    assert run(_get(ready)).auto_status == "queued"
    assert run(sink.export_ready()) == []  # não exporta de novo
    assert sorted(p.name for p in sink.outbox.iterdir()) == [f"{ready}.json"]


def test_kill_switch_bloqueia_exportacao(fresh_db, sink):
    run(_batch())
    sink.kill("teste")
    assert run(sink.export_ready()) == []
    assert list(sink.outbox.iterdir()) == []
    assert sink.unkill() is True
    assert len(run(sink.export_ready())) == 1


def test_resultado_enviado_marca_lote_como_postado(fresh_db, sink):
    bid = run(_batch(auto_status="queued"))
    (sink.results / f"{bid}.json").write_text(json.dumps({"batch_id": bid, "status": "sent"}))
    assert run(sink.ingest_results(NOW)) == {bid: "sent"}
    batch = run(_get(bid))
    assert (batch.auto_status, batch.status) == ("sent", "posted")
    assert list(sink.results.iterdir()) == []


@pytest.mark.parametrize("status", ["failed", "unknown", "estranho"])
def test_resultado_ruim_avisa_admin_e_nao_marca_postado(fresh_db, sink, status):
    bid = run(_batch(auto_status="queued"))
    (sink.results / f"{bid}.json").write_text(json.dumps({"batch_id": bid, "status": status}))
    run(sink.ingest_results(NOW))
    batch = run(_get(bid))
    assert batch.status == "delivered_admin"
    assert batch.auto_status in {"failed", "unknown"}
    assert sink.telegram.messages and sink.telegram.messages[0][0] == ADMIN


def test_alertas_do_servico_vao_para_o_admin(fresh_db, sink):
    (sink.alerts / "1.json").write_text(json.dumps({"level": "error", "message": "DESLIGADO: ban"}))
    assert run(sink.forward_alerts()) == 1
    assert "DESLIGADO: ban" in sink.telegram.messages[0][1]
    assert list(sink.alerts.iterdir()) == []


def test_alerta_fica_se_telegram_falhar(fresh_db, sink):
    sink.telegram = FakeTelegram(fail_on=1)
    (sink.alerts / "1.json").write_text(json.dumps({"message": "x"}))
    assert run(sink.forward_alerts()) == 0
    assert len(list(sink.alerts.iterdir())) == 1


def test_comandos_wa_off_on_status(fresh_db, sink, monkeypatch):
    monkeypatch.setattr(wu.settings, "whatsapp_auto", True)
    bot = AdminBot(FakeTelegram(), ADMIN)
    bot.register("wa_off", sink.cmd_off)
    bot.register("wa_on", sink.cmd_on)
    bot.register("wa_status", sink.cmd_status)
    assert "DESLIGADO" in run(bot.handle_update(_update("/wa_off número em revisão")))
    assert sink.killed and sink.kill_reason() == "número em revisão"
    assert "número em revisão" in run(bot.handle_update(_update("/wa_status")))
    assert "removido" in run(bot.handle_update(_update("/wa_on")))
    assert not sink.killed
    # De outro chat: ignorado.
    assert run(bot.handle_update(_update("/wa_on", chat="999"))) is None


def test_wa_on_nao_liga_se_whatsapp_auto_false(fresh_db, sink, monkeypatch):
    monkeypatch.setattr(wu.settings, "whatsapp_auto", False)
    sink.kill("x")
    assert "WHATSAPP_AUTO=false" in run(sink.cmd_on(""))
    assert sink.killed


def test_agente_exige_fila_assistida_para_o_automatico(monkeypatch):
    monkeypatch.setattr(agent_mod.settings, "whatsapp_auto", True)
    monkeypatch.setattr(agent_mod.settings, "whatsapp_enabled", False)
    with pytest.raises(agent_mod.ConfigError, match="WHATSAPP_ENABLED"):
        agent_mod.MarketingAgent()


def test_padrao_desligado():
    from config.settings import Settings

    s = Settings(_env_file=None, openrouter_api_key="x", telegram_bot_token="y")
    assert (s.whatsapp_auto, s.whatsapp_enabled) == (False, False)


def test_process_completo(fresh_db, sink):
    bid = run(_batch())
    run(sink.process(NOW))
    assert (sink.outbox / f"{bid}.json").exists()

    async def all_batches():
        async with AsyncSession(engine) as s:
            return (await s.execute(select(WhatsAppBatch))).scalars().all()

    assert [b.auto_status for b in run(all_batches())] == ["queued"]
