"""Respostas ao admin em HTML válido; alertas e fotos não entram em loop. Sem rede."""
from __future__ import annotations

import asyncio
import re

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from core.admin_bot import AdminBot
from models.db import WhatsAppBatch
from services.sinks.waha_group import WahaGroupSink
from services.sinks.whatsapp_queue import WhatsAppQueueSink
from services.telegram import TelegramError
from tests.test_waha_group import FakeWaha
from tests.test_whatsapp_queue import ADMIN, DIGEST_TIME, FakeTelegram, _queue, _update

# Tags que o Telegram aceita em parse_mode=HTML; qualquer outro "<" quebra a mensagem.
_TAG = re.compile(r"</?(b|i|u|s|code|pre|a)(\s[^>]*)?>")


def run(coro):
    return asyncio.run(coro)


def _html_valido(text: str) -> bool:
    return "<" not in _TAG.sub("", text)


class StrictTelegram(FakeTelegram):
    """Recusa HTML inválido como o Telegram faz."""

    async def send_message(self, chat_id, text):
        if not _html_valido(text):
            raise TelegramError("can't parse entities")
        return await super().send_message(chat_id, text)


def test_respostas_do_bot_chegam_ao_admin_mesmo_com_sinais_de_menor_e_maior(fresh_db):
    tg = StrictTelegram()
    bot = AdminBot(tg, ADMIN)

    async def eco(arg):
        return f"campo não reconhecido: {arg!r}"

    bot.register("eco", eco)
    for text in ("/feito abc", "/cupom_ok x", "/eco <img src=x>", "/nada"):
        run(bot.handle_update(_update(text)))
    assert len(tg.messages) == 4
    assert "&lt;número do lote&gt;" in tg.messages[0][1]
    assert "&lt;img src=x&gt;" in tg.messages[2][1]


def test_feito_com_numero_enorme_responde_uso(fresh_db):
    tg = FakeTelegram()
    assert run(AdminBot(tg, ADMIN).handle_update(_update("/feito 99999999999999999999999"))).startswith("Uso")
    assert len(tg.messages) == 1


def test_wa_status_com_motivo_cheio_de_html_chega(fresh_db):
    tg = StrictTelegram()
    sink = WahaGroupSink(tg, FakeWaha(), ADMIN)
    bot = AdminBot(tg, ADMIN)
    bot.register("wa_off", sink.cmd_off)
    bot.register("wa_status", sink.cmd_status)
    run(bot.handle_update(_update("/wa_off ban <x>")))
    run(bot.handle_update(_update("/wa_status", uid=2)))
    assert len(tg.messages) == 2 and "&lt;x&gt;" in tg.messages[1][1]


def test_foto_invalida_nao_reenvia_o_texto_do_lote(fresh_db):
    class BadPhoto(FakeTelegram):
        async def send_photo(self, chat_id, photo_url, caption):
            raise TelegramError("wrong file identifier")

    run(_queue("pet", 2))
    tg = BadPhoto()
    sink = WhatsAppQueueSink(tg, ADMIN)
    for _ in range(3):
        run(sink.process(DIGEST_TIME))
    assert len(tg.messages) == 1

    async def batches():
        async with AsyncSession(engine) as s:
            return (await s.execute(select(WhatsAppBatch))).scalars().all()

    assert [b.status for b in run(batches())] == ["delivered_admin"]
