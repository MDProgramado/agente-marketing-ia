"""Laço próprio do WhatsApp: ritmo entre envios e desligamento sem post em "sending". Só mocks."""
from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
from datetime import timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
from config.settings import Settings, engine, settings
from core import wa_state
from core.agent import MarketingAgent
from core.scheduler import SchedulerService
from models.db import ScheduledPost
from services.waha import WahaError
from tests.test_waha_group import (  # noqa: F401  (waha é fixture)
    NOW,
    PET,
    TEC,
    FakeTelegram,
    FakeWaha,
    add,
    make_sink,
    sent,
    status_of,
    waha,
)


def run(coro):
    return asyncio.run(coro)


class SlowWaha(FakeWaha):
    """Para dentro do envio até o teste liberar."""

    def __init__(self):
        super().__init__()
        self.sending, self.release = asyncio.Event(), asyncio.Event()

    async def _send(self, box, args):
        self.sending.set()
        await self.release.wait()
        return await super()._send(box, args)


class TimedWaha(FakeWaha):
    def __init__(self):
        super().__init__()
        self.times: list[float] = []

    async def _send(self, box, args):
        self.times.append(time.monotonic())
        return await super()._send(box, args)


@pytest.fixture
def always(waha, monkeypatch):  # noqa: F811
    """Laço de verdade usa o relógio real: janela de 24 h e rodada curtíssima."""
    monkeypatch.setattr(settings, "posting_hours_start", 0)
    monkeypatch.setattr(settings, "posting_hours_end", 24)
    monkeypatch.setattr(settings, "whatsapp_tick_seconds", 0.02)


def add_now(channel=PET, **kw):
    from datetime import UTC, datetime

    return add(channel, when=datetime.now(UTC), **kw)


async def wait_for(condition, timeout=20):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.02)


async def _sending() -> int:
    async with AsyncSession(engine) as s:
        return len((await s.execute(select(ScheduledPost.id).where(ScheduledPost.status == "sending"))).all())


# --- ritmo ---

@pytest.mark.parametrize("jitter, second_at", [(0.0, 150), (0.5, 180), (1.0, 240)])  # 126, 180 e 234 s
def test_dois_grupos_respeitam_o_intervalo_em_rodadas_diferentes(waha, jitter, second_at):  # noqa: F811
    first, second = add(PET, when=NOW - timedelta(minutes=2)), add(TEC, when=NOW - timedelta(minutes=1))
    client = FakeWaha()
    sink = make_sink(client, at=jitter)
    out = {}
    for seconds in range(0, 301, 30):  # rodadas de WHATSAPP_TICK_SECONDS
        if run(sink.process(NOW + timedelta(seconds=seconds))):
            out[seconds] = client.sent[-1]
    assert out == {0: PET, second_at: TEC}
    assert (status_of(first), status_of(second)) == ("published", "published")


def test_laco_respeita_o_intervalo_no_relogio_real(always, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_min_seconds_between", 1)
    add_now(PET)
    add_now(TEC)
    client = TimedWaha()
    sink = make_sink(client)

    async def go():
        task = asyncio.create_task(sink.run_loop())
        await wait_for(lambda: len(client.times) == 2)
        sink.request_stop()
        await asyncio.wait_for(task, 10)

    run(go())
    assert sorted(client.sent) == sorted([PET, TEC])
    # O intervalo conta do início da rodada; a folga cobre o tempo até o envio em si.
    assert client.times[1] - client.times[0] >= 0.8


def test_intervalo_vale_tambem_depois_de_falha(waha):  # noqa: F811
    add(PET)
    add(TEC)
    client = FakeWaha()
    client.fail = WahaError(422, "x")
    sink = make_sink(client)
    run(sink.process(NOW))
    client.fail = None
    assert run(sink.process(NOW + timedelta(seconds=30))) == 0
    assert run(sink.process(NOW + timedelta(seconds=180))) == 1


def test_limite_por_grupo_continua_valendo_com_rodada_curta(waha, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "whatsapp_max_per_group_per_day", 2)
    sent(PET, 60)
    for _ in range(3):
        add(PET)
    sink = make_sink()
    assert sum(run(sink.process(NOW + timedelta(minutes=m))) for m in range(0, 120, 5)) == 1


@pytest.mark.parametrize("status", ["STARTING", WahaError("sem_conexao", "x")])
def test_reinicio_do_waha_nao_desliga_em_tres_rodadas_curtas(waha, status):  # noqa: F811
    add()
    sink = make_sink(FakeWaha(status))
    for seconds in range(0, 600, 30):
        run(sink.process(NOW + timedelta(seconds=seconds)))
    assert run(wa_state.get_kill()) is None and run(wa_state.get_errors()) == 2
    run(sink.process(NOW + timedelta(seconds=600)))
    assert "3 erros seguidos" in run(wa_state.get_kill()).reason


def test_rodada_configuravel():
    s = Settings(_env_file=None, openrouter_api_key="x", telegram_bot_token="y")
    assert s.whatsapp_tick_seconds == 30
    with pytest.raises(ValueError, match="maior que zero"):
        Settings(_env_file=None, openrouter_api_key="x", telegram_bot_token="y", whatsapp_tick_seconds=0)


# --- laço ---

def test_laco_recupera_interrompidos_e_sobrevive_a_erro(always):
    calls = []
    sink = make_sink()

    async def recover():
        calls.append("recover")
        raise RuntimeError("x")

    async def process():
        calls.append("process")
        if calls.count("process") == 3:
            sink.request_stop()
        raise RuntimeError("x")

    sink.recover_interrupted, sink.process = recover, process
    run(asyncio.wait_for(sink.run_loop(), 10))
    assert calls == ["recover", "process", "process", "process"]


def test_scheduler_do_telegram_nao_mexe_no_que_o_whatsapp_esta_enviando(waha):  # noqa: F811
    wa, tg = add(status="sending", sending_at=NOW), add("-100pet", status="sending", destination="telegram")
    assert run(SchedulerService(FakeTelegram()).recover_interrupted()) == 1
    assert (status_of(wa), status_of(tg)) == ("sending", "unknown")


# --- desligamento ---

def test_parada_durante_a_espera_e_imediata(always, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_tick_seconds", 3600)
    client = FakeWaha()
    sink = make_sink(client)

    async def go():
        task = asyncio.create_task(sink.run_loop())
        await wait_for(lambda: client.status_calls)
        sink.request_stop()
        await asyncio.wait_for(task, 10)

    run(go())


def test_parada_durante_a_digitacao_devolve_o_post_a_fila(always):
    pid = add_now()
    client = FakeWaha()
    sink = make_sink(client)

    async def stop():
        sink.request_stop()

    client.on_typing = stop
    run(asyncio.wait_for(sink.run_loop(), 10))
    assert client.sent == [] and status_of(pid) == "pending"


def _agent(sink, monkeypatch) -> MarketingAgent:
    """Agente com tudo parado, menos o laço do WhatsApp."""

    async def forever(*_, **__):
        await asyncio.Event().wait()

    class Idle:
        run_loop = staticmethod(forever)
        write_heartbeat = staticmethod(lambda: None)

    async def aclose():
        agent.closed = not (await _sending())

    monkeypatch.setattr(agent_mod, "WatchlistJob", lambda _: Idle())
    monkeypatch.setattr(settings, "coupons_enabled", False)
    agent = MarketingAgent.__new__(MarketingAgent)
    agent.scheduler, agent.metrics, agent.admin_bot, agent.waha = Idle(), Idle(), None, sink
    agent.flash_loop, agent.run, agent.aclose = forever, forever, aclose
    return agent


def test_agente_que_para_espera_o_envio_em_andamento(always, monkeypatch):
    pid, other = add_now(PET), add_now(TEC)

    async def go():
        client = SlowWaha()
        agent = _agent(make_sink(client), monkeypatch)
        task = asyncio.create_task(agent.start())
        await asyncio.wait_for(client.sending.wait(), 20)
        task.cancel()  # Ctrl+C ou SIGTERM
        await asyncio.sleep(0.1)
        assert not task.done()  # esperando a mensagem terminar
        client.release.set()
        await asyncio.wait_for(task, 10)
        assert agent.closed  # recursos liberados só depois, sem nada em "sending"
        return client

    client = run(go())
    assert client.sent == [PET]
    assert (status_of(pid), status_of(other)) == ("published", "pending")


def test_envio_que_nao_termina_nao_prende_o_desligamento(always, monkeypatch, caplog_loguru):
    monkeypatch.setattr(agent_mod, "WAHA_STOP_SECONDS", 0.05)
    pid = add_now()

    async def go():
        client = SlowWaha()
        task = asyncio.create_task(_agent(make_sink(client), monkeypatch).start())
        await asyncio.wait_for(client.sending.wait(), 20)
        task.cancel()
        await asyncio.wait_for(task, 10)

    run(go())
    assert "não terminou a tempo" in caplog_loguru.text
    # Na próxima subida vira "unknown", com aviso; nunca é reenviado.
    assert status_of(pid) == "sending"
    run(make_sink().recover_interrupted())
    assert status_of(pid) == "unknown"


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM com handler só no Linux")
def test_sigterm_do_docker_stop_encerra_com_cuidado(always, monkeypatch):
    pid = add_now()

    async def go():
        client = SlowWaha()
        agent = _agent(make_sink(client), monkeypatch)

        async def killer():
            await client.sending.wait()
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(0.1)
            client.release.set()

        helper = asyncio.create_task(killer())
        await asyncio.wait_for(agent.start(), 30)
        await helper
        assert agent.closed

    run(go())
    assert status_of(pid) == "published"
