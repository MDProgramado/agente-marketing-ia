"""Fila assistida do WhatsApp: formato, lotes, entrega ao admin e /feito. Só mocks."""
from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import services.sinks.whatsapp_queue as wq
from config.settings import Settings, engine
from core.admin_bot import OFFSET_KEY, AdminBot, _get_state
from models.db import ScheduledPost, WhatsAppBatch
from models.offer import Offer
from services.caption import ExpiredCouponError
from services.sinks.base import Sink
from services.sinks.telegram import TelegramSink
from services.sinks.whatsapp_queue import WhatsAppQueueSink, digest_slot, mark_batch_posted
from services.telegram import TelegramError
from services.whatsapp_format import build_digest, clean_text, format_offer_whatsapp

ADMIN = "777"
# 16:00 UTC = 13:00 em São Paulo (horário de fechamento padrão 9,13,19).
DIGEST_TIME = datetime(2026, 11, 28, 16, 5, tzinfo=UTC)
OFF_HOUR = datetime(2026, 11, 28, 17, 5, tzinfo=UTC)  # 14:05 local
LINK = "https://s.shopee.com.br/wa1"
TAG = re.compile(r"<[^>]*>")


class FakeTelegram:
    def __init__(self, fail_on: int | None = None):
        self.messages: list[tuple[str, str]] = []
        self.photos: list[tuple[str, str, str]] = []
        self.fail_on = fail_on
        self.calls = 0

    def _tick(self):
        self.calls += 1
        if self.fail_on is not None and self.calls == self.fail_on:
            raise TelegramError("falha simulada")

    async def send_message(self, chat_id, text):
        self._tick()
        self.messages.append((chat_id, text))
        return self.calls

    async def send_photo(self, chat_id, photo_url, caption):
        self._tick()
        self.photos.append((chat_id, photo_url, caption))
        return self.calls


def _offer(**kw):
    base = dict(source="shopee", item_id="1", title="Fone *Pro* <b>X</b> _top_", image="https://cdn/1.jpg",
                link_product="https://shopee.com.br/p/1", price_now=80.0, discount_pct=40,
                price_ref_type="seller_discount", rating=4.8)
    return Offer(**{**base, **kw})


def run(coro):
    return asyncio.run(coro)


# --- formato ---

def test_formato_whatsapp_sem_html_e_com_link_no_fim():
    text = format_offer_whatsapp(_offer(), "Som incrível <script>x</script> 🎧", LINK)
    assert "<" not in text and ">" not in text and not TAG.search(text)
    assert text.splitlines()[0] == "*Fone Pro bX/b top*"
    assert "_Som incrível scriptx/script 🎧_" in text
    assert "💰 *R$ 80,00*" in text and "🏷️ 40% de desconto na Shopee" in text
    assert text.rstrip().endswith(f"👉 {LINK}")


def test_preco_desconto_e_link_vem_do_offer_nao_do_llm():
    copy = "Só R$ 1,00 com 99% off! Cupom FAKE10 em https://golpe.com promoção"
    text = format_offer_whatsapp(_offer(), copy, LINK)
    for proibido in ("R$ 1,00", "99%", "golpe.com", "FAKE10", "promoção"):
        assert proibido not in text
    assert "R$ 80,00" in text and "40%" in text and LINK in text


def test_formato_whatsapp_regra_de_por_e_cupom():
    now = datetime(2026, 11, 28, 12, tzinfo=UTC)
    text = format_offer_whatsapp(
        _offer(price_ref=100.0, price_ref_type="own_history", coupon_code="FONE10", coupon_min_value=50.0,
               coupon_valid_until=now + timedelta(hours=3), price_is_lowest=True), "", LINK, now=now)
    assert "💰 ~R$ 100,00~ → *R$ 80,00* _(preço mediano dos últimos 30 dias)_" in text
    assert "📉 Menor preço dos últimos 30 dias" in text
    assert "🎟️ Cupom: *FONE10* (compras a partir de R$ 50,00)" in text
    for ref_type in ("was", "lowest", "list", "seller_discount"):
        text = format_offer_whatsapp(_offer(price_ref=100.0, price_ref_type=ref_type), "", LINK)
        assert "~" not in text and "R$ 100,00" not in text
    with pytest.raises(ExpiredCouponError):
        format_offer_whatsapp(_offer(coupon_code="X10", coupon_valid_until=now - timedelta(1)), "", LINK, now=now)


def test_digest_tem_titulo_e_rodape_fixos():
    text = build_digest("TÍTULO", "RODAPÉ", ["a", "b"])
    assert text.startswith("TÍTULO") and text.endswith("RODAPÉ")
    assert "1️⃣ a" in text and "2️⃣ b" in text


def test_clean_text():
    assert clean_text("**a**  _b_ ~c~ `d` <e>") == "a b c d e"


def test_horas_de_fechamento_configuraveis():
    s = Settings(_env_file=None, openrouter_api_key="x", telegram_bot_token="y", whatsapp_digest_hours="19, 9,13")
    assert s.whatsapp_digest_hours == [9, 13, 19]
    with pytest.raises(ValueError):
        Settings(_env_file=None, openrouter_api_key="x", telegram_bot_token="y", whatsapp_digest_hours="9,25")
    with pytest.raises(ValueError):
        Settings(_env_file=None, openrouter_api_key="x", telegram_bot_token="y", whatsapp_digest_size=7)


# --- sinks ---

def test_sinks_implementam_a_interface():
    assert issubclass(TelegramSink, Sink) and issubclass(WhatsAppQueueSink, Sink)
    with pytest.raises(ValueError, match="ADMIN_CHAT_ID"):
        WhatsAppQueueSink(FakeTelegram(), admin_chat_id="")


def test_telegram_sink_publica_no_canal_do_post():
    tg = FakeTelegram()
    post = ScheduledPost(product_name="x", channel_id="-100c", image_url="https://i", caption="cap",
                         scheduled_time=DIGEST_TIME)
    run(TelegramSink(tg).send(post))
    assert tg.photos == [("-100c", "https://i", "cap")]


async def _queue(niche, n, created=DIGEST_TIME - timedelta(hours=1), **kw):
    sink = WhatsAppQueueSink(FakeTelegram(), admin_chat_id=ADMIN)
    ids = []
    async with AsyncSession(engine) as s:
        for i in range(n):
            post = ScheduledPost(
                product_name=f"{niche} {i}", niche=niche, channel_id=f"wa:{niche}", destination="whatsapp",
                image_url=f"https://cdn/{niche}{i}.jpg", caption=f"*{niche} {i}*\n👉 https://s.shopee.com.br/{i}",
                scheduled_time=created, created_at=created, status="draft", **kw,
            )
            s.add(post)
            await s.commit()
            await s.refresh(post)
            ids.append(post.id)
    for pid in ids:
        async with AsyncSession(engine) as s:
            await sink.send(await s.get(ScheduledPost, pid))
    return ids


async def _items():
    async with AsyncSession(engine) as s:
        return (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars().all()


async def _batches():
    async with AsyncSession(engine) as s:
        return (await s.execute(select(WhatsAppBatch).order_by(WhatsAppBatch.id))).scalars().all()


def test_send_so_enfileira(fresh_db):
    run(_queue("pet", 2))
    assert {p.status for p in run(_items())} == {"wa_queued"}
    assert run(_batches()) == []


def test_fora_do_horario_nao_fecha_lote(fresh_db):
    run(_queue("pet", 3))
    assert digest_slot(OFF_HOUR) is None
    assert run(WhatsAppQueueSink(FakeTelegram(), ADMIN).close_due_batches(OFF_HOUR)) == []


def test_fecha_um_lote_por_nicho_com_ate_n_ofertas(fresh_db, monkeypatch):
    monkeypatch.setattr(wq.settings, "whatsapp_digest_size", 4)
    run(_queue("pet", 6))
    run(_queue("moda", 1))
    sink = WhatsAppQueueSink(FakeTelegram(), ADMIN)
    created = run(sink.close_due_batches(DIGEST_TIME))
    assert len(created) == 2
    batches = {b.niche: b for b in run(_batches())}
    assert (batches["pet"].item_count, batches["moda"].item_count) == (4, 1)
    assert batches["pet"].text.startswith("🔥 *Ofertas de Pet* — 28/11")
    assert batches["pet"].text.rstrip().endswith("Preços e estoque podem mudar a qualquer momento._")
    # Mesmo horário de novo: não fecha outro lote; as 2 de pet que sobraram esperam.
    assert run(sink.close_due_batches(DIGEST_TIME + timedelta(minutes=20))) == []
    status = [p.status for p in run(_items()) if p.niche == "pet"]
    assert status.count("wa_batched") == 4 and status.count("wa_queued") == 2
    # Próximo horário (19h local = 22h UTC) fecha o resto.
    assert len(run(sink.close_due_batches(datetime(2026, 11, 28, 22, 1, tzinfo=UTC)))) == 1


def test_item_velho_ou_com_cupom_vencido_nao_entra(fresh_db):
    run(_queue("pet", 1, created=DIGEST_TIME - timedelta(hours=30)))
    run(_queue("pet", 1, coupon_code="X10", coupon_valid_until=DIGEST_TIME - timedelta(minutes=1)))
    run(_queue("pet", 1))
    run(WhatsAppQueueSink(FakeTelegram(), ADMIN).close_due_batches(DIGEST_TIME))
    assert [p.status for p in run(_items())] == ["expired", "expired", "wa_batched"]


def test_entrega_ao_admin_texto_copiavel_e_imagens(fresh_db):
    run(_queue("pet", 2))
    tg = FakeTelegram()
    sink = WhatsAppQueueSink(tg, ADMIN)
    run(sink.process(DIGEST_TIME))
    (batch,) = run(_batches())
    assert batch.status == "delivered_admin"
    chat, text = tg.messages[0]
    assert chat == ADMIN
    assert f"<code>/feito {batch.id}</code>" in text
    assert "<pre>" in text and "*pet 0*" in text and "*pet 1*" in text
    assert [p[0] for p in tg.photos] == [ADMIN, ADMIN]
    assert [p[1] for p in tg.photos] == ["https://cdn/pet0.jpg", "https://cdn/pet1.jpg"]
    assert len(json.loads(batch.admin_message_ids)) == 3
    # Entregue uma vez só.
    run(sink.process(DIGEST_TIME + timedelta(minutes=10)))
    assert len(tg.messages) == 1


def test_falha_na_entrega_tenta_de_novo(fresh_db):
    run(_queue("pet", 1))
    sink = WhatsAppQueueSink(FakeTelegram(fail_on=1), ADMIN)
    run(sink.process(DIGEST_TIME))
    assert run(_batches())[0].status == "closed"
    sink.telegram = FakeTelegram()
    run(sink.deliver_pending(DIGEST_TIME))
    assert run(_batches())[0].status == "delivered_admin"


def test_lote_longo_vai_em_varios_blocos(fresh_db, monkeypatch):
    monkeypatch.setattr(wq, "TELEGRAM_TEXT_LIMIT", 200)
    run(_queue("pet", 2))
    tg = FakeTelegram()
    run(WhatsAppQueueSink(tg, ADMIN).process(DIGEST_TIME))
    assert len(tg.messages) == 3 and all("<pre>" in t for _, t in tg.messages[1:])


# --- /feito ---

def _update(text, chat=ADMIN, uid=1):
    return {"update_id": uid, "message": {"chat": {"id": int(chat)}, "text": text}}


def test_feito_marca_lote_como_postado(fresh_db):
    run(_queue("pet", 2))
    run(WhatsAppQueueSink(FakeTelegram(), ADMIN).process(DIGEST_TIME))
    batch_id = run(_batches())[0].id
    tg = FakeTelegram()
    bot = AdminBot(tg, ADMIN)
    reply = run(bot.handle_update(_update(f"/feito {batch_id}")))
    assert "marcado como postado" in reply
    assert run(_batches())[0].status == "posted"
    assert {p.status for p in run(_items())} == {"published"}
    assert "já estava marcado" in run(bot.handle_update(_update(f"/feito@MeuBot {batch_id}")))


def test_feito_so_aceita_o_admin(fresh_db):
    run(_queue("pet", 1))
    run(WhatsAppQueueSink(FakeTelegram(), ADMIN).process(DIGEST_TIME))
    tg = FakeTelegram()
    bot = AdminBot(tg, ADMIN)
    assert run(bot.handle_update(_update("/feito 1", chat="999"))) is None
    assert tg.messages == []
    assert run(_batches())[0].status == "delivered_admin"


def test_feito_argumento_invalido_e_lote_nao_entregue(fresh_db):
    bot = AdminBot(FakeTelegram(), ADMIN)
    assert "Uso:" in run(bot.handle_update(_update("/feito abc")))
    assert "não existe" in run(bot.handle_update(_update("/feito 42")))
    run(_queue("pet", 1))
    run(WhatsAppQueueSink(FakeTelegram(), ADMIN).close_due_batches(DIGEST_TIME))
    assert run(mark_batch_posted(run(_batches())[0].id)).startswith("ainda não foi entregue")


def test_lotes_e_ajuda(fresh_db):
    bot = AdminBot(FakeTelegram(), ADMIN)
    assert "Nenhum lote" in run(bot.handle_update(_update("/lotes")))
    assert "/feito" in run(bot.handle_update(_update("/ajuda")))
    assert "desconhecido" in run(bot.handle_update(_update("/xyz")))
    assert run(bot.handle_update(_update("texto qualquer"))) is None


def test_poll_guarda_offset(fresh_db):
    class Tg(FakeTelegram):
        offsets = []

        async def get_updates(self, offset=None, timeout=25):
            self.offsets.append(offset)
            return [_update("/ajuda", uid=10), _update("/lotes", uid=11)] if offset is None else []

    tg = Tg()
    bot = AdminBot(tg, ADMIN)
    assert run(bot.poll_once()) == 2
    assert run(_get_state(OFFSET_KEY)) == "12"
    run(bot.poll_once())
    assert tg.offsets == [None, 12]


# --- agente: sub_ids separados por destino ---

def test_agente_gera_post_tg_e_item_wa_com_links_proprios(fresh_db):
    from tests.test_agent_dry_run import NODE, _make_agent

    agent, calls = _make_agent([NODE])
    agent.whatsapp = WhatsAppQueueSink(FakeTelegram(), ADMIN)
    assert run(agent.run()) == 1
    tg_post, wa_item = run(_items())
    assert (tg_post.destination, tg_post.status) == ("telegram", "pending")
    assert (wa_item.destination, wa_item.status, wa_item.channel_id) == (
        "whatsapp", "wa_queued", f"wa:{tg_post.niche}",
    )
    # sub_id da Shopee só aceita [A-Za-z0-9]: o grupo vai sem o "grupo_".
    assert json.loads(tg_post.sub_ids) == ["tg", "tecnologia", f"p{tg_post.id}"]
    assert json.loads(wa_item.sub_ids) == ["wa", "tecnologia", f"p{wa_item.id}"]
    assert calls["sub_ids"] == [json.loads(tg_post.sub_ids), json.loads(wa_item.sub_ids)]
    assert "<" not in wa_item.caption and wa_item.caption.rstrip().endswith(wa_item.affiliate_link)


def test_scheduler_nao_publica_item_do_whatsapp_no_telegram(fresh_db):
    from core.scheduler import SchedulerService

    run(_queue("tecnologia", 1))
    tg = FakeTelegram()
    run(SchedulerService(tg).process_pending_posts(DIGEST_TIME))
    assert tg.photos == [] and tg.messages == []


def test_metricas_separam_whatsapp_e_telegram(fresh_db):
    from core.metrics import MetricsJob
    from tests.test_metrics import _conv, _page, _perf, _shopee

    async def seed():
        async with AsyncSession(engine) as s:
            for dest, ch in (("telegram", "-100pet"), ("whatsapp", "wa:pet")):
                s.add(ScheduledPost(product_name=dest, niche="pet", channel_id=ch, destination=dest,
                                    status="published", scheduled_time=DIGEST_TIME))
            await s.commit()

    run(seed())
    shopee, _ = _shopee([_page(_conv("c1", "tg-pet-p1", 1.0), _conv("c2", "wa-pet-p2", 3.0))])
    run(MetricsJob(shopee).run_once())
    perf = {row[2]: row[5] for row in run(_perf())}
    assert perf == {"-100pet": 1.0, "wa:pet": 3.0}


def test_dashboard_mostra_lotes_a_postar(fresh_db):
    from fastapi.testclient import TestClient

    from dashboard.app import app

    run(_queue("pet", 1))
    run(WhatsAppQueueSink(FakeTelegram(), ADMIN).process(DIGEST_TIME))
    r = TestClient(app).get("/", auth=("admin", "senha-de-teste"))
    assert "WhatsApp: lotes para postar" in r.text
    assert f"#{run(_batches())[0].id}" in r.text
