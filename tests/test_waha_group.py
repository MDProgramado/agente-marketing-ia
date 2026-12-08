"""Grupos do WhatsApp pelo WAHA: limites, aquecimento, aprovação, kill switch. Só mocks."""
from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
import core.operator as op
import core.scheduler as sched_mod
from config.settings import Settings, engine, settings
from core import wa_state
from core.admin_bot import AdminBot
from core.scheduler import SchedulerService
from models.db import ScheduledPost
from models.migrations import _m014_mensagem_do_whatsapp
from services.sinks.waha_group import WahaGroupSink
from services.telegram import TelegramError
from services.waha import WahaError
from tests.test_whatsapp_queue import ADMIN, FakeTelegram, _update

PET, TEC = "120363000000000001@g.us", "120363000000000002@g.us"
# 15:00 UTC = 12:00 em São Paulo (dentro da janela padrão 8–22).
NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
IMAGE = "https://cdn/x.jpg"


def run(coro):
    return asyncio.run(coro)


class FakeWaha:
    def __init__(self, status="WORKING"):
        self.status = status  # texto ou exceção
        self.fail: Exception | None = None
        self.on_typing = None
        self.status_calls = 0
        self.typed: list[float] = []
        self.images: list[tuple] = []
        self.texts: list[tuple] = []

    async def session_status(self):
        self.status_calls += 1
        if isinstance(self.status, Exception):
            raise self.status
        return self.status

    async def typing(self, chat_id, seconds):
        self.typed.append(seconds)
        if self.on_typing:
            await self.on_typing()

    async def _send(self, box, args):
        if self.fail:
            raise self.fail
        box.append(args)
        return f"true_{args[0]}_{len(self.images) + len(self.texts)}"

    async def send_image(self, *args):
        return await self._send(self.images, args)

    async def send_text(self, *args):
        return await self._send(self.texts, args)

    @property
    def sent(self):
        return [a[0] for a in self.images + self.texts]


class Rng:
    """uniform() no ponto pedido do intervalo (0 = mínimo, 1 = máximo)."""

    def __init__(self, at=0.5):
        self.at = at

    def uniform(self, a, b):
        return a + (b - a) * self.at


@pytest.fixture
def waha(fresh_db, monkeypatch):
    for name, value in {
        "whatsapp_mode": "waha", "whatsapp_groups": {"pet": PET, "tecnologia": TEC},
        "whatsapp_max_per_group_per_day": 6, "whatsapp_max_per_day": 30, "whatsapp_min_minutes_per_group": 30,
        "whatsapp_min_seconds_between": 180, "whatsapp_warmup_start": None, "whatsapp_item_ttl_hours": 24,
        "posting_hours_start": 8, "posting_hours_end": 22, "timezone": "America/Sao_Paulo",
    }.items():
        monkeypatch.setattr(settings, name, value)


def make_sink(client=None, tg=None, at=0.5) -> WahaGroupSink:
    return WahaGroupSink(tg or FakeTelegram(), client or FakeWaha(), ADMIN, rng=Rng(at))


async def _add(channel=PET, status="pending", when=NOW, **kw) -> int:
    base = dict(product_name="Produto", channel_id=channel, niche="pet" if channel == PET else "tecnologia",
                image_url=IMAGE, caption="*legenda*", scheduled_time=when, created_at=when, status=status,
                destination="whatsapp")
    async with AsyncSession(engine) as s:
        post = ScheduledPost(**{**base, **kw})
        s.add(post)
        await s.commit()
        await s.refresh(post)
        return post.id


def add(*args, **kw) -> int:
    return run(_add(*args, **kw))


def sent(channel, minutes_ago, n=1, status="published"):
    """``n`` mensagens que já saíram há ``minutes_ago`` minutos."""
    at = NOW - timedelta(minutes=minutes_ago)
    for _ in range(n):
        add(channel, status=status, when=at, sending_at=at, posted_at=at)


async def _get(post_id):
    async with AsyncSession(engine) as s:
        return await s.get(ScheduledPost, post_id)


def status_of(post_id) -> str:
    return run(_get(post_id)).status


# --- envio ---

def test_envia_foto_com_legenda_depois_de_digitar(waha):
    pid = add()
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 1
    assert client.images == [(PET, IMAGE, "*legenda*")] and client.texts == []
    assert len(client.typed) == 1 and 2 <= client.typed[0] <= 4
    post = run(_get(pid))
    assert (post.status, post.wa_message_id, post.telegram_message_id) == ("published", f"true_{PET}_1", None)
    assert post.posted_at is not None and post.sending_at is not None


@pytest.mark.parametrize("image", ["", "AgACAgEAAxkBAAI-file-id-do-telegram"])
def test_oferta_sem_imagem_usa_send_text(waha, image):
    add(image_url=image)
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 1
    assert client.texts == [(PET, "*legenda*")] and client.images == []


def test_no_maximo_um_por_tick_o_mais_antigo_primeiro(waha):
    new = add(PET, when=NOW - timedelta(hours=1))
    old = add(TEC, when=NOW - timedelta(hours=2))
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 1
    assert (status_of(old), status_of(new)) == ("published", "pending")
    assert client.sent == [TEC]


def test_falha_na_digitacao_nao_impede_o_envio(waha):
    add()
    client = FakeWaha()

    async def boom():
        raise WahaError(501, "sem digitação neste motor")

    client.on_typing = boom
    assert run(make_sink(client).process(NOW)) == 1


def test_nao_mexe_em_post_do_telegram_nem_na_fila_assistida(waha):
    tg = add("-100pet", destination="telegram")
    queue = add("wa:pet", status="wa_queued")
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 0
    assert client.sent == [] and (status_of(tg), status_of(queue)) == ("pending", "wa_queued")


def test_scheduler_do_telegram_nao_envia_post_de_grupo(waha):
    pid = add()
    tg = FakeTelegram()
    assert run(SchedulerService(tg).process_pending_posts(NOW)) == 0
    assert tg.photos == [] and status_of(pid) == "pending"


def test_grupo_fora_da_configuracao_nao_recebe(waha):
    pid = add("120363999999999999@g.us")
    assert run(make_sink().process(NOW)) == 0
    assert status_of(pid) == "pending"


# --- limites ---

def test_limite_por_grupo_libera_os_outros_grupos(waha):
    sent(PET, 60, n=6)
    pet, tec = add(PET, when=NOW - timedelta(hours=2)), add(TEC)
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 1
    assert client.sent == [TEC]
    assert (status_of(pet), status_of(tec)) == ("pending", "published")


def test_limite_total_do_dia(waha, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_max_per_day", 4)
    sent(PET, 60, n=2)
    sent(TEC, 90, n=2)
    add()
    assert run(make_sink().process(NOW)) == 0


def test_envio_incerto_conta_e_falha_nao(waha, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_max_per_group_per_day", 2)
    sent(PET, 60, status="failed")
    sent(PET, 60, status="unknown")
    assert run(wa_state.count_by_group(NOW - timedelta(days=1))) == {PET: 1}
    add()
    assert run(make_sink().process(NOW)) == 1
    add()
    assert run(make_sink().process(NOW + timedelta(hours=1))) == 0


def test_limite_zera_no_dia_seguinte_no_fuso_local(waha, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_max_per_group_per_day", 1)
    # 23:30 UTC de ontem = 20:30 de ontem em SP: não conta hoje.
    at = datetime(2026, 12, 7, 23, 30, tzinfo=UTC)
    add(status="published", when=at, sending_at=at)
    add()
    assert run(make_sink().process(NOW)) == 1


@pytest.mark.parametrize("minutes, expected", [(29, 0), (30, 1)])
def test_intervalo_por_grupo(waha, minutes, expected):
    sent(PET, minutes)
    add()
    assert run(make_sink().process(NOW)) == expected


@pytest.mark.parametrize("at, seconds, expected", [
    (0.0, 125, 0), (0.0, 127, 1),  # -30%: 126 s
    (0.5, 179, 0), (0.5, 181, 1),  # 180 s
    (1.0, 233, 0), (1.0, 235, 1),  # +30%: 234 s
])
def test_intervalo_entre_quaisquer_envios_com_variacao(waha, at, seconds, expected):
    sent(TEC, seconds / 60)
    add(PET)
    assert run(make_sink(at=at).process(NOW)) == expected


@pytest.mark.parametrize("hour_utc, expected", [(10, 0), (11, 1), (0, 1), (1, 0)])
def test_janela_de_horario(waha, hour_utc, expected):
    # UTC-3: 10h→7h (fora), 11h→8h (dentro), 0h→21h (dentro), 1h→22h (fora).
    now = datetime(2026, 12, 9, hour_utc, 30, tzinfo=UTC)
    add(when=now)
    assert run(make_sink().process(now)) == expected


# --- aquecimento ---

@pytest.mark.parametrize("days, group, total, warm", [
    (-3, 2, 8, -3), (0, 2, 8, 0), (7, 2, 8, 7), (8, 4, 16, 8), (14, 4, 16, 14), (15, 6, 30, None),
])
def test_aquecimento_nas_tres_faixas(waha, monkeypatch, days, group, total, warm):
    monkeypatch.setattr(settings, "whatsapp_warmup_start", date(2026, 12, 8) - timedelta(days=days))
    assert run(_limits()) == wa_state.Limits(group, total, warm)


async def _limits():
    return wa_state.current_limits(NOW)


def test_aquecimento_usa_o_menor_valor(waha, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_warmup_start", date(2026, 12, 8))
    monkeypatch.setattr(settings, "whatsapp_max_per_group_per_day", 1)
    monkeypatch.setattr(settings, "whatsapp_max_per_day", 5)
    assert wa_state.current_limits(NOW) == wa_state.Limits(1, 5, 0)


def test_aquecimento_segura_o_envio(waha, monkeypatch):
    sent(PET, 60, n=2)
    add()
    monkeypatch.setattr(settings, "whatsapp_warmup_start", date(2026, 12, 8))
    assert run(make_sink().process(NOW)) == 0
    monkeypatch.setattr(settings, "whatsapp_warmup_start", None)
    assert run(make_sink().process(NOW)) == 1


# --- fluxo do agente e aprovação ---

def _agent(monkeypatch, approval=False):
    from tests.test_agent_dry_run import NODE, _make_agent

    monkeypatch.setattr(settings, "require_approval", approval)
    monkeypatch.setattr(agent_mod.random, "choice", lambda seq: "pet" if "pet" in seq else seq[0])
    return _make_agent([NODE])


async def _by_destination():
    async with AsyncSession(engine) as s:
        rows = (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars().all()
    return {p.destination: p for p in rows}


def test_oferta_vira_post_pendente_do_grupo_com_link_proprio(waha, monkeypatch):
    agent, calls = _agent(monkeypatch)
    assert run(agent.run()) == 1
    posts = run(_by_destination())
    wa = posts["whatsapp"]
    assert (wa.status, wa.channel_id, wa.niche) == ("pending", PET, "pet")
    assert wa.parent_post_id == posts["telegram"].id
    assert wa.image_url == posts["telegram"].image_url == "https://cdn/img.jpg"
    assert wa.caption.startswith("*Fone de Ouvido Bluetooth*") and "<" not in wa.caption
    assert calls["sub_ids"][-1] == ["wa", "pet", f"p{wa.id}"]


def test_nicho_sem_grupo_nao_cria_nada(waha, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_groups", {"tecnologia": TEC})
    agent, calls = _agent(monkeypatch)
    assert run(agent.run()) == 1
    assert set(run(_by_destination())) == {"telegram"}
    assert len(calls["links"]) == 1  # nem gasta link de afiliado


def test_modo_fila_continua_como_antes(waha, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_mode", "fila")
    agent, _ = _agent(monkeypatch)
    run(agent.run())
    assert set(run(_by_destination())) == {"telegram"}  # fila desligada (WHATSAPP_ENABLED=false)


def test_aprovacao_held_pending_published(waha, monkeypatch):
    agent, _ = _agent(monkeypatch, approval=True)
    run(agent.run())
    posts = run(_by_destination())
    wa_id = posts["whatsapp"].id
    assert posts["whatsapp"].status == "wa_held"
    sink = make_sink()
    assert run(sink.process(NOW)) == 0
    # Como no Hermes: a aprovação não depende do WHATSAPP_MODE do processo.
    monkeypatch.setattr(settings, "whatsapp_mode", "fila")
    run(op.approve_post(posts["telegram"].id, now=NOW))
    assert status_of(wa_id) == "pending"
    assert run(sink.process(NOW)) == 1
    assert status_of(wa_id) == "published"


def test_prazo_conta_da_aprovacao(waha):
    old = NOW - timedelta(hours=30)
    tg = add("-100pet", status="awaiting_approval", when=old, destination="telegram")
    wa = add(status="wa_held", when=old, parent_post_id=tg)
    run(op.approve_post(tg, now=NOW))
    run(SchedulerService(FakeTelegram()).expire_stale(NOW))
    assert status_of(wa) == "pending"


@pytest.mark.parametrize("parent, child", [("awaiting_approval", "wa_held"), ("pending", "pending")])
def test_rejeicao_cancela_o_post_do_grupo(waha, parent, child):
    tg = add("-100pet", status=parent, destination="telegram")
    wa = add(status=child, parent_post_id=tg)
    run(op.reject_post(tg))
    assert (status_of(tg), status_of(wa)) == ("rejected", "rejected")


def test_rejeicao_nao_muda_o_que_ja_saiu(waha):
    tg = add("-100pet", status="pending", destination="telegram")
    wa = add(status="published", parent_post_id=tg)
    run(op.reject_post(tg))
    assert status_of(wa) == "published"


def test_aprovacao_expirada_cancela_o_post_do_grupo(waha):
    old = NOW - timedelta(hours=49)
    tg = add("-100pet", status="awaiting_approval", when=old, destination="telegram")
    wa = add(status="wa_held", when=old, parent_post_id=tg)
    run(SchedulerService(FakeTelegram()).expire_stale(NOW))
    assert (status_of(tg), status_of(wa)) == ("expired", "expired")


# --- cupom e prazo ---

@pytest.mark.parametrize("valid_until", [NOW - timedelta(minutes=1), None])
def test_cupom_vencido_cancela(waha, valid_until):
    pid = add(coupon_code="TECH10", coupon_valid_until=valid_until)
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 0  # mesmo antes de o scheduler expirar
    run(SchedulerService(FakeTelegram()).process_pending_posts(NOW))
    assert status_of(pid) == "expired" and client.sent == []


def test_cupom_valido_sai(waha):
    add(coupon_code="TECH10", coupon_valid_until=NOW + timedelta(hours=1))
    assert run(make_sink().process(NOW)) == 1


def test_pendente_velho_expira_pelo_prazo_do_whatsapp(waha, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_item_ttl_hours", 5)
    monkeypatch.setattr(settings, "pending_ttl_hours", 24)
    wa, fresh = add(when=NOW - timedelta(hours=6)), add(when=NOW - timedelta(hours=4))
    tg = add("-100x", when=NOW - timedelta(hours=6), destination="telegram")
    assert run(SchedulerService(FakeTelegram()).expire_stale(NOW)) == 1
    assert [status_of(i) for i in (wa, fresh, tg)] == ["expired", "pending", "pending"]


def test_prazo_do_telegram_nao_vale_para_o_grupo(waha, monkeypatch):
    monkeypatch.setattr(settings, "pending_ttl_hours", 1)
    wa = add(when=NOW - timedelta(hours=6))
    run(SchedulerService(FakeTelegram()).expire_stale(NOW))
    assert status_of(wa) == "pending"


# --- kill switch pela sessão ---

@pytest.mark.parametrize("status", ["SCAN_QR_CODE", "STOPPED", "FAILED", "PASSKEY_REQUIRED",
                                     WahaError(401, "WAHA HTTP 401"), WahaError(404, "WAHA HTTP 404")])
def test_sessao_caida_liga_o_kill_switch_e_avisa_uma_vez(waha, status):
    pid = add()
    tg, client = FakeTelegram(), FakeWaha(status)
    sink = make_sink(client, tg)
    for i in range(3):
        assert run(sink.process(NOW + timedelta(minutes=10 * i))) == 0
    assert client.sent == [] and status_of(pid) == "pending"
    assert run(wa_state.get_kill()).by == "agente"
    assert len(tg.messages) == 1 and tg.messages[0][0] == ADMIN and "/wa_on" in tg.messages[0][1]


def test_kill_switch_sobrevive_ao_reinicio_e_so_sai_com_wa_on(waha):
    add()
    run(make_sink(FakeWaha("FAILED")).process(NOW))
    client = FakeWaha()  # sessão voltou, processo novo
    sink = make_sink(client)
    assert run(sink.process(NOW)) == 0 and client.sent == []
    run(sink.cmd_on(""))
    assert run(sink.process(NOW)) == 1


def test_sem_nada_a_enviar_a_sessao_caida_so_fica_registrada(waha):
    run(make_sink(FakeWaha("SCAN_QR_CODE")).process(NOW))
    assert run(wa_state.get_kill()) is None
    assert run(wa_state.last_session_status()) == "SCAN_QR_CODE"


@pytest.mark.parametrize("status", ["STARTING", WahaError("sem_conexao", "WAHA inacessível"),
                                     WahaError(503, "WAHA HTTP 503", uncertain=True)])
def test_reinicio_do_waha_so_desliga_no_terceiro_erro(waha, status):
    pid = add()
    sink = make_sink(FakeWaha(status))
    for i in range(2):
        run(sink.process(NOW + timedelta(minutes=10 * i)))
        assert run(wa_state.get_kill()) is None
    run(sink.process(NOW + timedelta(minutes=20)))
    assert "3 erros seguidos" in run(wa_state.get_kill()).reason
    assert status_of(pid) == "pending"  # nada foi tentado: não perde a vez


def test_waha_que_volta_envia_e_zera_os_erros(waha):
    add()
    client = FakeWaha("STARTING")
    sink = make_sink(client)
    run(sink.process(NOW))
    client.status = "WORKING"
    assert run(sink.process(NOW + timedelta(minutes=10))) == 1
    assert run(wa_state.get_errors()) == 0


def test_status_da_sessao_tem_cache_de_60_segundos(waha):
    client = FakeWaha()
    sink = make_sink(client)
    for seconds, calls in ((0, 1), (59, 1), (60, 2)):
        run(sink.process(NOW + timedelta(seconds=seconds)))
        assert client.status_calls == calls


def test_aviso_que_falha_e_repetido_ate_chegar(waha):
    add()
    tg = FakeTelegram(fail_on=1)
    sink = make_sink(FakeWaha("FAILED"), tg)
    run(sink.process(NOW))
    assert tg.messages == [] and run(wa_state.get_kill()).notified is False
    for _ in range(3):
        run(sink.process(NOW))
    assert len(tg.messages) == 1


# --- kill switch por erros; nunca reenvia ---

def test_tres_erros_seguidos_ligam_o_kill_switch(waha):
    ids = [add(when=NOW - timedelta(minutes=9 - i)) for i in range(4)]
    tg, client = FakeTelegram(), FakeWaha()
    client.fail = WahaError(422, "WAHA HTTP 422")
    sink = make_sink(client, tg)
    for i in range(4):
        run(sink.process(NOW + timedelta(minutes=i)))
    assert [status_of(i) for i in ids] == ["failed", "failed", "failed", "pending"]
    assert "3 erros seguidos" in run(wa_state.get_kill()).reason
    assert len(tg.messages) == 1


def test_sucesso_zera_a_contagem_de_erros(waha):
    client = FakeWaha()
    sink = make_sink(client)
    for i, fail in enumerate([True, True, False, True, True]):
        add(when=NOW)
        client.fail = WahaError(400, "x") if fail else None
        run(sink.process(NOW + timedelta(hours=i)))
    assert run(wa_state.get_errors()) == 2 and run(wa_state.get_kill()) is None


@pytest.mark.parametrize("error, outcome, warnings", [
    (WahaError(422, "x"), "failed", 0),
    (WahaError("sem_conexao", "x"), "failed", 0),
    (WahaError("rede", "x", uncertain=True), "unknown", 1),
    (RuntimeError("bug"), "unknown", 1),
])
def test_post_com_erro_nunca_e_reenviado(waha, error, outcome, warnings):
    pid = add()
    tg, client = FakeTelegram(), FakeWaha()
    client.fail = error
    sink = make_sink(client, tg)
    run(sink.process(NOW))
    assert status_of(pid) == outcome and len(tg.messages) == warnings
    client.fail = None
    assert run(sink.process(NOW + timedelta(hours=2))) == 0
    assert client.sent == []


def test_dois_processos_enviam_uma_vez_so(waha):
    add()
    client = FakeWaha()

    async def both():
        return await asyncio.gather(make_sink(client).process(NOW), make_sink(client).process(NOW))

    assert sum(run(both())) == 1 and len(client.sent) == 1


def test_wa_off_durante_a_digitacao_devolve_o_post_a_fila(waha):
    pid = add()
    client = FakeWaha()
    sink = make_sink(client)

    async def off():
        await sink.cmd_off("parar")

    client.on_typing = off
    assert run(sink.process(NOW)) == 0
    post = run(_get(pid))
    assert client.sent == [] and (post.status, post.sending_at) == ("pending", None)


def test_sending_interrompido_vira_unknown_com_aviso(waha):
    pid = add(status="sending", sending_at=NOW)
    tg_post = add("-100pet", status="sending", sending_at=NOW, destination="telegram")
    tg = FakeTelegram()
    sink = make_sink(tg=tg)
    assert run(sink.recover_interrupted()) == 1
    assert (status_of(pid), status_of(tg_post)) == ("unknown", "sending")
    assert len(tg.messages) == 1 and f"#{pid}" in tg.messages[0][1]
    assert run(sink.recover_interrupted()) == 0 and len(tg.messages) == 1
    assert run(sink.process(NOW + timedelta(hours=2))) == 0


# --- scheduler ---

class _StopLoop(Exception):
    pass


def test_scheduler_chama_o_sink_e_sobrevive_a_erro_dele(waha, monkeypatch):
    calls = []

    class Broken:
        async def recover_interrupted(self):
            calls.append("recover")
            raise RuntimeError("x")

        async def process(self):
            calls.append("process")
            raise RuntimeError("x")

    async def stop(_):
        raise _StopLoop

    monkeypatch.setattr(sched_mod.asyncio, "sleep", stop)
    svc = SchedulerService(FakeTelegram(), waha=Broken())
    svc.write_heartbeat = lambda: calls.append("heartbeat")
    with pytest.raises(_StopLoop):
        run(svc.run_loop())
    assert calls == ["recover", "process", "heartbeat"]


# --- comandos do admin ---

def test_comandos_wa_off_on_status(waha, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_warmup_start", datetime.now(UTC).date())
    now = datetime.now(UTC)
    add(PET, status="published", when=now, sending_at=now)
    add(TEC, when=now)
    sink = make_sink()
    bot = AdminBot(FakeTelegram(), ADMIN)
    for name in ("off", "on", "status"):
        bot.register(f"wa_{name}", getattr(sink, f"cmd_{name}"))

    assert "DESLIGADO" in run(bot.handle_update(_update("/wa_off número em revisão")))
    kill = run(wa_state.get_kill())
    assert (kill.reason, kill.by, kill.notified) == ("número em revisão", "admin", True)
    status = run(bot.handle_update(_update("/wa_status")))
    assert "número em revisão" in status and "Sessão: WORKING" in status
    assert "aquecimento" in status and "2 por grupo, 8 no total" in status
    assert "pet: 1/2" in status and "tecnologia: 0/2" in status and "Fila pendente: 1" in status
    assert "LIGADO" in run(bot.handle_update(_update("/wa_on")))
    assert run(wa_state.get_kill()) is None
    assert run(bot.handle_update(_update("/wa_off", chat="999"))) is None  # outro chat: ignorado
    assert run(wa_state.get_kill()) is None


def test_wa_on_avisa_se_a_sessao_continua_caida(waha):
    assert "SCAN_QR_CODE" in run(make_sink(FakeWaha("SCAN_QR_CODE")).cmd_on(""))
    assert "indisponível" in run(make_sink(FakeWaha(WahaError("sem_conexao", "x"))).cmd_on(""))


def test_kill_switch_ilegivel_conta_como_ligado(waha):
    run(wa_state._write(wa_state.KILL_KEY, "{quebrado"))
    add()
    assert run(make_sink().process(NOW)) == 0


# --- configuração ---

def _settings(**kw):
    return Settings(_env_file=None, openrouter_api_key="x", telegram_bot_token="y", **kw)


def test_configuracao_padrao(monkeypatch):
    s = _settings()
    assert (s.whatsapp_mode, s.whatsapp_groups, s.whatsapp_warmup_start) == ("fila", {}, None)
    assert (s.whatsapp_max_per_group_per_day, s.whatsapp_max_per_day) == (6, 30)
    assert (s.whatsapp_min_minutes_per_group, s.whatsapp_min_seconds_between) == (30, 180)


def test_configuracao_do_env(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "WAHA")
    monkeypatch.setenv("WHATSAPP_GROUPS", f'{{"pet": "{PET}", "casa": "5511999999999-1600000000@g.us"}}')
    monkeypatch.setenv("WHATSAPP_WARMUP_START", "2026-12-08")
    s = _settings()
    assert s.whatsapp_mode == "waha" and s.whatsapp_groups["pet"] == PET
    assert s.whatsapp_warmup_start == date(2026, 12, 8)
    for name in ("WHATSAPP_MODE", "WHATSAPP_GROUPS", "WHATSAPP_WARMUP_START"):
        monkeypatch.setenv(name, "")
    s = _settings()
    assert (s.whatsapp_mode, s.whatsapp_groups, s.whatsapp_warmup_start) == ("fila", {}, None)


@pytest.mark.parametrize("kw, match", [
    ({"whatsapp_groups": '{"naoexiste": "1@g.us"}'}, "nichos desconhecidos"),
    ({"whatsapp_groups": '{"pet": "-1001234"}'}, "id de grupo inválido"),
    ({"whatsapp_groups": '{"pet": "123@newsletter"}'}, "id de grupo inválido"),
    ({"whatsapp_groups": '{"pet": "1203...@g.us"}'}, "texto de exemplo"),
    ({"whatsapp_groups": '{"pet": '}, "não é JSON válido"),
    ({"whatsapp_groups": "[]"}, "objeto JSON"),
    ({"whatsapp_mode": "baileys"}, "fila"),
    ({"whatsapp_warmup_start": "08/12/2026"}, "date"),
    ({"whatsapp_max_per_day": 0}, "maior que zero"),
    ({"whatsapp_min_seconds_between": -1}, "negativos"),
])
def test_configuracao_invalida(kw, match):
    with pytest.raises(ValueError, match=match):
        _settings(**kw)


@pytest.mark.parametrize("name", ["waha_api_key", "whatsapp_groups", "admin_chat_id"])
def test_agente_exige_a_configuracao_do_modo_waha(waha, monkeypatch, name):
    monkeypatch.setattr(settings, "waha_api_key", "k" * 32)
    monkeypatch.setattr(settings, "admin_chat_id", ADMIN)
    monkeypatch.setattr(settings, name, type(getattr(settings, name))())
    with pytest.raises(agent_mod.ConfigError, match=name.upper()):
        agent_mod.MarketingAgent()


def test_agente_no_modo_waha_registra_os_comandos_e_dispensa_a_fila(waha, monkeypatch):
    monkeypatch.setattr(settings, "waha_api_key", "k" * 32)
    monkeypatch.setattr(settings, "admin_chat_id", ADMIN)
    monkeypatch.setattr(settings, "whatsapp_enabled", True)
    agent = agent_mod.MarketingAgent()
    assert isinstance(agent.waha, WahaGroupSink) and agent.whatsapp is None
    assert agent.scheduler.waha is agent.waha
    assert {"wa_off", "wa_on", "wa_status"} <= set(agent.admin_bot.handlers)
    run(agent.aclose())


def test_migracao_014_e_idempotente(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE scheduled_posts (id INTEGER PRIMARY KEY)"))
        for _ in range(2):
            _m014_mensagem_do_whatsapp(conn)
        assert "wa_message_id" in {c["name"] for c in inspect(conn).get_columns("scheduled_posts")}
    eng.dispose()


def test_aviso_ao_admin_escapa_html(waha):
    class Strict(FakeTelegram):
        async def send_message(self, chat_id, text):
            if "<" in text:
                raise TelegramError("can't parse entities")
            return await super().send_message(chat_id, text)

    add()
    tg = Strict()
    run(make_sink(FakeWaha(WahaError(400, "erro <x>")), tg).process(NOW))
    assert len(tg.messages) == 1 and "&lt;x&gt;" in tg.messages[0][1]
