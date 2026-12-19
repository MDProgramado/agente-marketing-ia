"""WhatsApp em lote (WHATSAPP_BATCH_SIZE) e destaques do dia. Só mocks, como em test_waha_group."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import engine, settings
from core import wa_state
from core.scheduler import start_of_local_day
from models.db import StockCandidate
from models.offer import Offer
from services.waha import WahaError
from services.whatsapp_format import format_offer_line
from tests.test_waha_group import IMAGE, NOW, PET, TEC, FakeWaha, _get, add, make_sink, run, status_of, waha  # noqa: F401
from tests.test_whatsapp_queue import FakeTelegram


@pytest.fixture
def batch(waha, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "whatsapp_batch_size", 3)
    monkeypatch.setattr(settings, "whatsapp_highlights_per_day", 0)


def item(n: int, channel=PET, score=80, when=NOW, **kw) -> int:
    return add(channel, when=when - timedelta(minutes=10 - n), score=score, product_name=f"Produto {n}",
               wa_line=f"*Produto {n}* · R$ {n},00\n👉 https://s.shopee.com.br/wa{n}", **kw)


def test_lote_com_n_itens_numa_mensagem_de_texto(batch):
    ids = [item(n) for n in (1, 2, 3, 4)]
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 1
    assert client.images == []
    [(chat, text)] = client.texts
    assert chat == PET
    lines = text.splitlines()
    assert lines[0] == "🔥 *Promo dos Pets* — ofertas da tarde"  # 12:00 em São Paulo
    assert "1️⃣ *Produto 1* · R$ 1,00" in lines and "👉 https://s.shopee.com.br/wa3" in lines
    assert "Produto 4" not in text  # o 4º fica para o próximo lote
    assert lines[-1] == settings.whatsapp_digest_footer.strip()
    posts = [run(_get(i)) for i in ids]
    assert [p.status for p in posts] == ["published", "published", "published", "pending"]
    assert {p.wa_batch_id for p in posts[:3]} == {ids[0]} and len({p.wa_message_id for p in posts[:3]}) == 1


def test_lote_incompleto_espera(batch):
    item(1)
    item(2)
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 0
    assert client.sent == []


def test_lote_parcial_no_fim_da_janela(batch):
    late = datetime(2026, 12, 9, 0, 45, tzinfo=UTC)  # 21:45 em São Paulo; a janela fecha às 22:00
    a, b = item(1, when=late), item(2, when=late)
    client = FakeWaha()
    assert run(make_sink(client).process(late)) == 1
    [(_, text)] = client.texts
    assert "ofertas da noite" in text and "Produto 1" in text and "Produto 2" in text
    assert status_of(a) == status_of(b) == "published"


def test_lote_parcial_perto_do_prazo_do_item(batch):
    old = NOW - timedelta(hours=settings.whatsapp_item_ttl_hours - 1)
    item(1, when=old)
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 1
    assert len(client.texts) == 1


def test_destaque_do_dia_sai_sozinho_com_foto(batch, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_highlights_per_day", 1)
    low, top = item(1, score=70), item(2, score=96)
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 1
    assert client.texts == [] and client.images == [(PET, IMAGE, "*legenda*")]
    assert status_of(top) == "published" and status_of(low) == "pending"
    assert run(_get(top)).wa_batch_id is None
    # Destaque do dia já usado: o próximo envio do grupo é lote, não destaque.
    assert run(wa_state.highlights_since(PET, start_of_local_day(NOW, settings.timezone))) == 1


def test_destaque_compara_com_o_estoque_do_grupo(batch, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_highlights_per_day", 2)

    async def stock():
        async with AsyncSession(engine) as s:
            for i, score in enumerate((99, 98)):
                s.add(StockCandidate(source="shopee", item_id=str(i), group="grupo_pet", category="pet",
                                     offer="{}", score=score, created_at=NOW - timedelta(hours=1),
                                     expires_at=NOW + timedelta(hours=20)))
            await s.commit()

    run(stock())
    item(1, score=90)  # boa, mas não está entre as 2 melhores do dia no grupo
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 0  # sem destaque e lote incompleto: espera
    item(2, score=99)
    assert run(make_sink(client).process(NOW)) == 1
    assert len(client.images) == 1 and client.texts == []


def test_limites_contam_mensagens_e_nao_ofertas(batch, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_max_per_group_per_day", 2)
    monkeypatch.setattr(settings, "whatsapp_min_minutes_per_group", 0)
    monkeypatch.setattr(settings, "whatsapp_min_seconds_between", 0)
    for n in range(1, 10):
        item(n)
    client = FakeWaha()
    sink = make_sink(client)
    assert run(sink.process(NOW)) == 1
    assert run(sink.process(NOW + timedelta(minutes=1))) == 1
    day = start_of_local_day(NOW, settings.timezone)
    assert run(wa_state.count_by_group(day)) == {PET: 2}  # 6 ofertas, 2 mensagens
    assert run(sink.process(NOW + timedelta(minutes=2))) == 0  # limite do grupo: 2 mensagens
    assert len(client.texts) == 2
    assert run(wa_state.published_by_group(day)) == {"grupo_pet": 2}


def test_envio_incerto_do_lote_nao_reenvia_nenhum_item(batch):
    ids = [item(n) for n in (1, 2, 3)]
    client = FakeWaha()
    client.fail = WahaError(503, "WAHA HTTP 503", uncertain=True)
    tg = FakeTelegram()
    assert run(make_sink(client, tg).process(NOW)) == 0
    assert [status_of(i) for i in ids] == ["unknown"] * 3
    assert any("não será reenviado" in text and f"#{ids[0]}" in text for _, text in tg.messages)
    client.fail = None
    assert run(make_sink(client, tg).process(NOW + timedelta(hours=1))) == 0
    assert client.sent == []


def test_desligamento_na_digitacao_devolve_o_lote_a_fila(batch):
    ids = [item(n) for n in (1, 2, 3)]
    client = FakeWaha()
    sink = make_sink(client)

    async def stop():
        sink.request_stop()

    client.on_typing = stop
    assert run(sink.process(NOW)) == 0
    posts = [run(_get(i)) for i in ids]
    assert [(p.status, p.wa_batch_id, p.sending_at) for p in posts] == [("pending", None, None)] * 3
    assert client.sent == []


def test_lote_e_por_grupo(batch):
    item(1, channel=TEC)
    item(2, channel=PET)
    item(3, channel=TEC)
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 0  # nenhum grupo tem 3 itens


def test_linha_da_oferta_no_lote():
    title = "Fonte Para Gato Elétrica Com Filtro De Carvão Ativado 2L Silenciosa"
    offer = Offer(source="shopee", item_id="1", title=title, image=None, link_product="https://shopee.com.br/p/1",
                  price_now=89.9, discount_pct=40, coupon_code="PET10", coupon_valid_until=NOW + timedelta(days=1))
    line = format_offer_line(offer, "https://s.shopee.com.br/wa1", now=NOW)
    head, link = line.splitlines()
    assert head.startswith("*Fonte Para Gato") and head.endswith("…* · R$ 89,90 · 40% off · cupom PET10")
    assert len(head) < 110 and link == "👉 https://s.shopee.com.br/wa1"


def test_item_do_grupo_nasce_com_a_linha_do_lote_e_o_score(fresh_db, monkeypatch):
    from tests.test_routing import NOW as ROUTING_NOW
    from tests.test_routing import PET_NODE, _make_agent, _pet_rule, _posts

    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-100pet"})
    monkeypatch.setattr(settings, "whatsapp_mode", "waha")
    monkeypatch.setattr(settings, "whatsapp_groups", {"grupo_pet": PET})
    agent, _ = _make_agent([PET_NODE])
    _pet_rule(agent, monkeypatch)
    run(agent.run(now=ROUTING_NOW))
    [tg, wa] = sorted(run(_posts()), key=lambda p: p.destination)
    assert (tg.destination, wa.destination) == ("telegram", "whatsapp")
    assert wa.wa_line.startswith("*") and wa.wa_line.endswith(f"👉 {wa.affiliate_link}")
    assert wa.score is not None and wa.score == tg.score


# --- /ml, cupom e relâmpago: sozinhos, como antes do lote ---

def test_item_sem_linha_de_lote_sai_sozinho_e_nao_gasta_destaque(batch, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_highlights_per_day", 1)
    item(1)
    manual = add(PET, when=NOW - timedelta(minutes=1), score=10)  # /ml: sem linha de lote
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 1
    assert client.images == [(PET, IMAGE, "*legenda*")] and client.texts == []  # não esperou o lote encher
    assert status_of(manual) == "published" and run(_get(manual)).wa_batch_id is None
    assert run(wa_state.highlights_since(PET, start_of_local_day(NOW, settings.timezone))) == 0


@pytest.mark.parametrize(("curated", "deal_kind", "has_line"), [
    (False, "regular", True),   # busca e estoque: vai em lote
    (True, "regular", False),   # /ml e cupom (curated)
    (False, "flash", False),    # relâmpago não espera o lote
])
def test_so_o_item_comum_ganha_a_linha_do_lote(waha, monkeypatch, curated, deal_kind, has_line):  # noqa: F811
    from sqlmodel import select

    from models.db import ScheduledPost
    from tests.test_on_demand import offer
    from tests.test_stock import _agent

    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    extra = {"deal_kind": deal_kind, "deal_ends_at": NOW + timedelta(hours=5)} if deal_kind == "flash" else {}
    agent, _ = _agent()
    o = offer("1", "Fonte Para Gato Elétrica 2L", **extra)
    [result] = run(agent._process_for_groups(o, "pet", groups=["grupo_pet"], now=NOW, curated=curated))
    assert result.ok

    async def wa_item():
        async with AsyncSession(engine) as s:
            query = select(ScheduledPost).where(ScheduledPost.destination == "whatsapp")
            return (await s.execute(query)).scalars().one()

    assert bool(run(wa_item()).wa_line) == has_line


def test_destaque_conta_a_candidata_renovada_hoje(batch, monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_highlights_per_day", 1)

    async def stock():
        async with AsyncSession(engine) as s:  # achada ontem, renovada hoje pela busca
            s.add(StockCandidate(source="shopee", item_id="9", group="grupo_pet", category="pet", offer="{}",
                                 score=99, created_at=NOW - timedelta(days=1), updated_at=NOW - timedelta(hours=1),
                                 expires_at=NOW + timedelta(hours=20)))
            await s.commit()

    run(stock())
    item(1, score=90)
    client = FakeWaha()
    assert run(make_sink(client).process(NOW)) == 0  # a 99 do estoque é a melhor do dia: a 90 não é destaque
