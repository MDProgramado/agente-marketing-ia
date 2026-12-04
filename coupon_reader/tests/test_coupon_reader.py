"""coupon_reader com um cliente do Telegram FALSO: sem rede, sem Telethon instalado."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from coupon_reader.config import ConfigError, load_config
from coupon_reader.list_channels import list_channels
from coupon_reader.login import login
from coupon_reader.reader import (
    ChannelNotFound,
    CouponReader,
    SessionInvalid,
    describe,
    poll_loop,
    run_session,
    serve,
)
from coupon_reader.store import MessageStore

CHANNEL = -1001234567890
SESSION = "s" * 40  # sessão falsa de baixa entropia (gitleaks no CI)
POSTED = datetime(2025, 12, 20, 13, 0, tzinfo=UTC)


def run(coro):
    return asyncio.run(coro)


def msg(msg_id, text="🎟️ TECHMELI 👉 R$250 OFF", date=POSTED):
    return SimpleNamespace(id=msg_id, message=text, date=date)


class FakeClient:
    """Só os métodos que o leitor pode usar. Qualquer outro (send_message,
    join, ...) levanta erro: o teste falha se o leitor tentar escrever."""

    ALLOWED = {
        "connect", "is_user_authorized", "iter_dialogs", "add_event_handler", "iter_messages",
        "run_until_disconnected", "is_connected", "disconnect", "calls", "history",
        "authorized", "fail_connect", "handlers", "on_run", "connected", "dialogs", "fail_messages",
    }

    def __init__(self, history=(), authorized=True, fail_connect=None, on_run=None, dialogs=None):
        self.calls: list[str] = []
        self.history = list(history)
        self.authorized = authorized
        self.fail_connect = fail_connect
        self.handlers: list = []
        self.on_run = on_run
        self.connected = False
        self.fail_messages = None
        ids = [-100555, CHANNEL, -100777] if dialogs is None else dialogs
        self.dialogs = [SimpleNamespace(id=i) for i in ids]

    def __getattribute__(self, name):
        if not name.startswith("__") and name not in FakeClient.ALLOWED:
            raise AssertionError(f"o leitor chamou {name}")
        return object.__getattribute__(self, name)

    async def connect(self):
        self.calls.append("connect")
        if self.fail_connect:
            raise self.fail_connect
        self.connected = True

    async def is_user_authorized(self):
        return self.authorized

    async def iter_dialogs(self):
        self.calls.append("iter_dialogs")
        for dialog in self.dialogs:
            yield dialog

    def add_event_handler(self, handler, event):
        self.calls.append("add_event_handler")
        self.handlers.append((handler, event))

    async def iter_messages(self, entity, limit, min_id=0):
        self.calls.append(f"iter_messages({entity},{limit},{min_id})")
        if self.fail_messages:
            raise self.fail_messages
        newer = [m for m in self.history if m.id > min_id]  # history: mais nova primeiro
        for m in newer[:limit]:
            yield m

    async def run_until_disconnected(self):
        self.calls.append("run_until_disconnected")
        if self.on_run:
            await self.on_run(self)
        self.connected = False

    def is_connected(self):
        return self.connected

    async def disconnect(self):
        self.calls.append("disconnect")
        self.connected = False


def files(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


# --- store ------------------------------------------------------------------

def test_grava_json_no_formato_do_agente_sem_tmp(tmp_path):
    store = MessageStore(tmp_path)
    assert store.save(10, POSTED, "🎟️ texto") is True
    assert files(store.inbox) == ["10.json"]
    data = json.loads((store.inbox / "10.json").read_text(encoding="utf-8"))
    assert data == {"msg_id": 10, "date": "2025-12-20T13:00:00+00:00", "text": "🎟️ texto"}


def test_mesmo_formato_que_a_ingestao_le(tmp_path):
    """Contrato com core/coupon_ingest.read_message (mesmos campos e tipos)."""
    store = MessageStore(tmp_path)
    store.save(11, datetime(2025, 12, 20, 13, 0), "x")  # sem fuso: UTC
    data = json.loads((store.inbox / "11.json").read_text(encoding="utf-8"))
    assert isinstance(data["msg_id"], int) and isinstance(data["text"], str)
    assert datetime.fromisoformat(data["date"]) == POSTED


@pytest.mark.parametrize("folder", ["inbox", "processed", "failed"])
def test_pula_id_que_ja_existe(tmp_path, folder):
    (tmp_path / folder).mkdir(parents=True)
    (tmp_path / folder / "12.json").write_text("{}", encoding="utf-8")
    store = MessageStore(tmp_path)
    assert store.save(12, POSTED, "novo") is False
    assert (tmp_path / folder / "12.json").read_text(encoding="utf-8") == "{}"


def test_id_antigo_nao_volta_depois_de_apagar_failed(tmp_path):
    store = MessageStore(tmp_path)
    assert store.save(20, POSTED, "a") and store.save(21, POSTED, "b")
    (tmp_path / "failed").mkdir()
    for name in ("20.json", "21.json"):  # o agente moveu para failed/ e o dono apagou
        (store.inbox / name).replace(tmp_path / "failed" / name)
        (tmp_path / "failed" / name).unlink()
    assert store.save(20, POSTED, "a") is False and store.save(21, POSTED, "b") is False
    assert store.last_id() == 21
    assert store.save(22, POSTED, "c") is True


def test_last_id_corrompido_vale_zero(tmp_path):
    store = MessageStore(tmp_path)
    store.last_id_path.write_text("lixo", encoding="utf-8")
    assert store.save(5, POSTED, "x") is True and store.last_id() == 5


def test_heartbeat(tmp_path):
    store = MessageStore(tmp_path)
    store.heartbeat(POSTED)
    assert (tmp_path / "reader_heartbeat").read_text(encoding="utf-8") == POSTED.isoformat()
    assert "reader_heartbeat" in files(tmp_path)


# --- reader -----------------------------------------------------------------

def test_so_texto_midia_sem_legenda_e_ignorada(tmp_path):
    reader = CouponReader(FakeClient(), CHANNEL, MessageStore(tmp_path))
    assert reader.save(msg(1, text=None)) is False  # foto sem legenda
    assert reader.save(msg(2, text="   ")) is False
    assert reader.save(msg(3, text="legenda da foto 🎟️")) is True
    assert files(tmp_path / "inbox") == ["3.json"]


def test_backfill_le_as_ultimas_30(tmp_path):
    client = FakeClient(history=[msg(i) for i in range(100, 60, -1)])
    reader = CouponReader(client, CHANNEL, MessageStore(tmp_path), backfill=30)
    assert run(reader.backfill()) == 30
    assert client.calls == [f"iter_messages({CHANNEL},30,0)"]
    assert len(files(tmp_path / "inbox")) == 30
    assert reader.store.last_id() == 100


def test_backfill_grava_da_mais_antiga_para_a_mais_nova(tmp_path):
    # O Telegram devolve 12, 11, 10; com o maior id já gravado, a ordem importa.
    client = FakeClient(history=[msg(12), msg(11), msg(10)])
    reader = CouponReader(client, CHANNEL, MessageStore(tmp_path), backfill=30)
    assert run(reader.backfill()) == 3
    assert files(tmp_path / "inbox") == ["10.json", "11.json", "12.json"]


def test_mensagem_de_outro_chat_e_ignorada(tmp_path):
    reader = CouponReader(FakeClient(), CHANNEL, MessageStore(tmp_path))
    run(reader.on_new_message(SimpleNamespace(chat_id=-100999, message=msg(5))))
    run(reader.on_new_message(SimpleNamespace(chat_id=CHANNEL, message=msg(6))))
    assert files(tmp_path / "inbox") == ["6.json"]


def test_erro_de_disco_nao_derruba_o_handler(tmp_path, caplog):
    store = MessageStore(tmp_path)

    def broken(*_):
        raise PermissionError("sem permissão")

    store.save = broken
    reader = CouponReader(FakeClient(), CHANNEL, store)
    with caplog.at_level(logging.ERROR, logger="coupon_reader"):
        run(reader.on_new_message(SimpleNamespace(chat_id=CHANNEL, message=msg(7))))
    assert "PermissionError" in caplog.text


# --- sessão / reconexão -----------------------------------------------------

def test_sessao_completa_handler_antes_do_backfill(tmp_path):
    async def chega_mensagem(client):
        handler, _event = client.handlers[0]
        await handler(SimpleNamespace(chat_id=CHANNEL, message=msg(50)))

    client = FakeClient(history=[msg(40), msg(41)], on_run=chega_mensagem)
    store = MessageStore(tmp_path)
    run(run_session(client, CHANNEL, store, "EVENTO", backfill=30))

    assert client.calls == ["connect", "iter_dialogs", "add_event_handler",
                            f"iter_messages({CHANNEL},30,0)", "run_until_disconnected"]
    assert client.handlers[0][1] == "EVENTO"
    assert files(store.inbox) == ["40.json", "41.json", "50.json"]
    assert (tmp_path / "reader_heartbeat").exists()


def test_sessao_nao_autorizada(tmp_path):
    client = FakeClient(authorized=False)
    with pytest.raises(SessionInvalid):
        run(run_session(client, CHANNEL, MessageStore(tmp_path), "EVENTO"))
    assert "add_event_handler" not in client.calls


def test_canal_fora_das_conversas_nao_registra_nada(tmp_path):
    client = FakeClient(dialogs=[-100555])
    with pytest.raises(ChannelNotFound):
        run(run_session(client, CHANNEL, MessageStore(tmp_path), "EVENTO"))
    assert "add_event_handler" not in client.calls
    assert "entre pelo convite" in describe(ChannelNotFound())


def test_reconexao_com_ids_gravados_busca_so_as_mais_novas(tmp_path):
    store = MessageStore(tmp_path)
    store.save(40, POSTED, "antiga")
    client = FakeClient(history=[msg(42), msg(41), msg(40), msg(39)])
    run(run_session(client, CHANNEL, store, "EVENTO", backfill=30))
    assert f"iter_messages({CHANNEL},100,40)" in client.calls
    assert files(store.inbox) == ["40.json", "41.json", "42.json"]


def poll_once(client, store, timeout=1.0):
    """Roda o poll_loop até a primeira volta completa e para."""
    reader = CouponReader(client, CHANNEL, store)

    async def go():
        task = asyncio.create_task(poll_loop(reader, store, interval=0.01, timeout=timeout))
        await asyncio.sleep(0.1)
        task.cancel()

    run(go())


def test_catch_up_recupera_mensagem_perdida_e_grava_heartbeat(tmp_path):
    store = MessageStore(tmp_path)
    store.save(40, POSTED, "já tinha")
    client = FakeClient(history=[msg(41), msg(40)])  # 41 chegou durante uma queda
    poll_once(client, store)
    assert files(store.inbox) == ["40.json", "41.json"]
    assert store.heartbeat_path.exists()


def test_sem_resposta_do_telegram_nao_grava_heartbeat(tmp_path, caplog):
    class FloodWait(Exception):
        seconds = 42

    store = MessageStore(tmp_path)
    client = FakeClient(history=[msg(1)])
    client.fail_messages = FloodWait()
    client.connected = True  # "conectado" segundo o cliente, mas sem resposta real
    with caplog.at_level(logging.WARNING, logger="coupon_reader"):
        poll_once(client, store)
    assert not store.heartbeat_path.exists()
    assert "pediu 42s de espera" in caplog.text


def test_catch_up_que_trava_nao_grava_heartbeat(tmp_path):
    class Hanging(FakeClient):
        async def iter_messages(self, entity, limit, min_id=0):
            await asyncio.sleep(10)
            yield msg(1)

    store = MessageStore(tmp_path)
    poll_once(Hanging(), store, timeout=0.02)
    assert not store.heartbeat_path.exists()


def test_sem_nada_gravado_o_catch_up_so_confirma_o_canal(tmp_path):
    store = MessageStore(tmp_path)
    client = FakeClient(history=[msg(5), msg(4)])
    reader = CouponReader(client, CHANNEL, store, backfill=0)
    assert run(reader.catch_up()) == 0
    assert files(store.inbox) == [] and client.calls == [f"iter_messages({CHANNEL},1,0)"]


def test_flood_wait_respeita_a_espera_pedida(tmp_path):
    class FloodWait(Exception):
        seconds = 120

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    run(serve(lambda: FakeClient(fail_connect=FloodWait()), lambda: "EVENTO", CHANNEL,
              MessageStore(tmp_path), sleep=fake_sleep, max_rounds=2))
    assert sleeps == [120, 120]


def test_reconecta_sozinho_com_backoff(tmp_path, caplog):
    clients = [
        FakeClient(fail_connect=ConnectionError(f"falhou com {SESSION}")),
        FakeClient(history=[msg(1)]),
        FakeClient(history=[msg(1), msg(2)]),
    ]
    made = iter(clients)
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    with caplog.at_level(logging.INFO, logger="coupon_reader"):
        run(serve(lambda: next(made), lambda: "EVENTO", CHANNEL, MessageStore(tmp_path),
                  sleep=fake_sleep, max_rounds=3))

    assert sleeps == [5, 5, 5]  # falha: 5 (depois 10); conexão boa zera o backoff
    assert files(tmp_path / "inbox") == ["1.json", "2.json"]
    assert all(c.calls[-1] == "disconnect" for c in clients)
    assert "ConnectionError" in caplog.text
    assert SESSION not in caplog.text  # a mensagem da exceção (e a sessão) não vão para o log


def test_backoff_dobra_ate_o_teto(tmp_path):
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    run(serve(lambda: FakeClient(fail_connect=OSError()), lambda: "EVENTO", CHANNEL,
              MessageStore(tmp_path), sleep=fake_sleep, max_rounds=8))
    assert sleeps == [5, 10, 20, 40, 80, 160, 300, 300]


def test_sessao_invalida_sobe_sem_insistir(tmp_path):
    made = []

    def make():
        made.append(FakeClient(authorized=False))
        return made[-1]

    with pytest.raises(SessionInvalid):
        run(serve(make, lambda: "EVENTO", CHANNEL, MessageStore(tmp_path), max_rounds=5))
    assert len(made) == 1


# --- config, login, list_channels -------------------------------------------

ENV = {"TG_API_ID": "12345", "TG_API_HASH": "h" * 32, "TG_SESSION": SESSION,
       "COUPON_CHANNEL_ID": str(CHANNEL), "COUPONS_DIR": "/data/coupons"}


def test_config_ok_e_repr_sem_segredos():
    cfg = load_config(ENV)
    assert (cfg.api_id, cfg.channel_id, cfg.backfill) == (12345, CHANNEL, 30)
    assert SESSION not in repr(cfg) and "h" * 32 not in repr(cfg)


@pytest.mark.parametrize("name", ["TG_API_ID", "TG_API_HASH", "TG_SESSION", "COUPON_CHANNEL_ID"])
def test_config_falta_variavel(name):
    env = {k: v for k, v in ENV.items() if k != name}
    with pytest.raises(ConfigError, match=f"^defina {name}$"):
        load_config(env)


def test_config_canal_nao_numerico_e_list_channels_sem_canal():
    with pytest.raises(ConfigError, match="COUPON_CHANNEL_ID deve ser um número inteiro"):
        load_config({**ENV, "COUPON_CHANNEL_ID": "@cupons"})
    env = {k: v for k, v in ENV.items() if k != "COUPON_CHANNEL_ID"}
    assert load_config(env, require_channel=False).channel_id is None


def test_list_channels_so_canais():
    dialogs = [
        SimpleNamespace(id=CHANNEL, title="Cupons ML", name="Cupons ML", is_channel=True),
        SimpleNamespace(id=42, title=None, name="Amigo", is_channel=False),
    ]

    class Client:
        async def iter_dialogs(self):
            for d in dialogs:
                yield d

    assert run(list_channels(Client())) == [(CHANNEL, "Cupons ML")]


def test_login_usa_as_respostas_e_devolve_a_sessao():
    asked: list[str] = []

    class Client:
        session = SimpleNamespace(save=lambda: SESSION)
        disconnected = False

        async def start(self, phone, code_callback, password):
            self.answers = (phone(), code_callback(), password())

        async def disconnect(self):
            self.disconnected = True

    def ask(prompt):
        asked.append(prompt)
        return "+5511900000000" if "Telefone" in prompt else "12345"

    client = Client()
    assert run(login(client, ask, lambda _p: "")) == SESSION
    assert client.answers == ("+5511900000000", "12345", "")
    assert client.disconnected
    assert len(asked) == 2
