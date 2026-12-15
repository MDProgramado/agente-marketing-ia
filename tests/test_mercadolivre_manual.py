"""Mercado Livre por entrada manual (/ml no bot do admin). Sem rede."""
from __future__ import annotations

import asyncio
import html
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from core.admin_bot import AdminBot
from models.db import Coupon, PriceHistory, ScheduledPost
from services.marketplaces.manual import (
    ManualEntryError,
    ManualMarketplaceAdapter,
    item_id_from_link,
    parse_ml_command,
    parse_price,
    validate_link,
)
from tests.test_whatsapp_queue import ADMIN, FakeTelegram

NOW = datetime(2026, 11, 28, 15, 0, tzinfo=UTC)  # 12:00 em São Paulo
LINK = "https://produto.mercadolivre.com.br/MLB-1234567890-fone-bluetooth-_JM?matt_tool=12345678&matt_word=afiliado"
SHORT = "https://meli.la/1AbCdEf"
PHOTO = "AgACAgEAAxkBAAIB-file-id"


def run(coro):
    return asyncio.run(coro)


# --- parse ---

def test_parse_completo_com_cupom_e_foto():
    e = parse_ml_command(f"tecnologia | Fone Bluetooth X | R$ 89,90 | {LINK} | FONE10 até 30/11 23:59",
                         photo_file_id=PHOTO, now=NOW)
    assert e.niche == "tecnologia"
    o = e.offer
    assert (o.source, o.item_id, o.title, o.price_now, o.image) == (
        "mercadolivre", "MLB1234567890", "Fone Bluetooth X", 89.9, PHOTO,
    )
    assert e.coupon_code == "FONE10"
    assert e.coupon_valid_until == datetime(2026, 12, 1, 2, 59, tzinfo=UTC)  # 23:59 em SP


def test_parse_tolerante_espacos_maiusculas_e_imagem_por_url():
    e = parse_ml_command(f"  PET|Cama pet|59.9|{SHORT}|https://http2.mlstatic.com/foto.jpg  ", now=NOW)
    assert (e.niche, e.offer.price_now, e.offer.image) == ("pet", 59.9, "https://http2.mlstatic.com/foto.jpg")
    assert e.offer.item_id.startswith("link-")
    assert e.coupon_code is None


@pytest.mark.parametrize(("text", "valor"), [
    ("R$ 1.234,56", 1234.56), ("89,90", 89.9), ("89.90", 89.9), ("1.299", 1299.0), ("15", 15.0),
])
def test_parse_price(text, valor):
    assert parse_price(text) == valor


@pytest.mark.parametrize(("arg", "msg"), [
    ("tecnologia | Fone | 89,90", "formato"),
    ("jardim | Fone | 89,90 | " + LINK, "categoria ou grupo desconhecido"),
    ("moda | Fone | 89,90 | " + LINK, "não tem grupo de destino com canal"),
    ("grupo_casa | Fone | 89,90 | " + LINK, "não tem canal"),
    ("tecnologia | Fone | grátis | " + LINK, "preço inválido"),
    ("tecnologia | Fone | 0 | " + LINK, "maior que zero"),
    ("tecnologia | Fone | 89,90 | https://amazon.com.br/x", "link não permitido"),
    ("tecnologia | Fone | 89,90 | http://produto.mercadolivre.com.br/MLB-1", "link não permitido"),
    ("tecnologia | Fone | 89,90 | https://mercadolivre.com.br.golpe.com/x", "link não permitido"),
    ("tecnologia | Fone | 89,90 | " + LINK + "&utm_source=x", "rastreio"),
    ("tecnologia | Fone | 89,90 | " + LINK + " | FONE10", "sem validade"),
    ("tecnologia | Fone | 89,90 | " + LINK + " | FONE10 até 01/11/2026 10:00", "já passou"),
    ("tecnologia | Fone | 89,90 | " + LINK + " | FONE10 até amanhã", "validade do cupom inválida"),
    ("tecnologia | Fone | 89,90 | " + LINK, "falta a imagem"),
    ("tecnologia | Fone | 89,90 | " + LINK + " | http://img.com/x.jpg", "https"),
])
def test_parse_invalido_com_mensagem_clara(arg, msg):
    with pytest.raises(ManualEntryError, match=msg):
        parse_ml_command(arg, now=NOW)


def test_preco_riscado_informado_nunca_vira_de():
    from services.caption import build_offer_caption

    e = parse_ml_command(f"tecnologia | Fone | 89,90 | {LINK} | de 129,90", photo_file_id=PHOTO, now=NOW)
    assert (e.offer.price_ref, e.offer.price_ref_type) == (129.9, "informado_pelo_admin")
    cap = build_offer_caption(e.offer, "", LINK)
    assert "129,90" not in cap and "<s>" not in cap
    assert "💰 R$ 89,90" in cap


def test_validacao_de_link_e_id():
    assert validate_link(SHORT) == SHORT
    assert validate_link("https://www.mercadolivre.com.br/p/MLB123456789?matt_tool=1") == "https://www.mercadolivre.com.br/p/MLB123456789?matt_tool=1"
    assert item_id_from_link("https://www.mercadolivre.com.br/p/MLB123456789") == "MLB123456789"
    assert item_id_from_link(SHORT) == item_id_from_link(SHORT + "/")  # estável


def test_adapter_devolve_o_proprio_link_e_nao_busca():
    adapter = ManualMarketplaceAdapter()
    offer = parse_ml_command(f"tecnologia | Fone | 89,90 | {LINK}", photo_file_id=PHOTO, now=NOW).offer
    assert run(adapter.make_affiliate_link(offer, ["tg", "x", "p1"])) == LINK
    assert run(adapter.search_offers("fone")) == []
    with pytest.raises(NotImplementedError):
        run(adapter.get_offers_by_ids(["MLB1"]))  # watchlist pula o ML


# --- fluxo ---

def _agent():
    from core.agent import MarketingAgent
    from services.marketplaces.shopee import ShopeeAdapter
    from tests.test_agent_dry_run import FakeCaption

    agent = MarketingAgent.__new__(MarketingAgent)
    agent.marketplace = ShopeeAdapter.__new__(ShopeeAdapter)
    agent.extra_adapters = {"mercadolivre": ManualMarketplaceAdapter()}
    agent.caption = FakeCaption()
    agent.admin_bot = AdminBot(FakeTelegram(), ADMIN)
    agent.admin_bot.register("ml", agent._cmd_ml)
    return agent


async def _all(model):
    async with AsyncSession(engine) as s:
        return (await s.execute(select(model))).scalars().all()


def test_oferta_manual_atravessa_o_fluxo(fresh_db):
    agent = _agent()
    valid = (datetime.now(UTC) + timedelta(days=2)).astimezone().strftime("%d/%m/%Y 23:59")
    entry = parse_ml_command(f"tecnologia | Fone Bluetooth X | 89,90 | {LINK} | ML10 até {valid}",
                             photo_file_id=PHOTO)
    reply = run(agent.add_manual_offer(entry))
    assert reply.startswith("✅") and "na fila" in reply
    (post,) = run(_all(ScheduledPost))
    assert (post.source, post.item_id, post.status) == ("mercadolivre", "MLB1234567890", "pending")
    assert post.image_url == PHOTO
    assert post.affiliate_link == LINK and html.escape(LINK) in post.caption
    assert "<code>ML10</code>" in post.caption
    (coupon,) = run(_all(Coupon))
    assert (coupon.source, coupon.status, coupon.item_id) == ("mercadolivre", "active", "MLB1234567890")
    obs = run(_all(PriceHistory))
    assert [(o.source, o.product_id, o.price) for o in obs] == [("mercadolivre", "MLB1234567890", 89.9)]


def test_oferta_manual_respeita_cooldown(fresh_db):
    agent = _agent()
    entry = parse_ml_command(f"tecnologia | Fone | 89,90 | {LINK}", photo_file_id=PHOTO, now=NOW)
    assert run(agent.add_manual_offer(entry, now=NOW)).startswith("✅")

    async def publish():
        from core.scheduler import SchedulerService

        async with AsyncSession(engine) as s:
            ids = (await s.execute(select(ScheduledPost.id))).scalars().all()
        for pid in ids:
            await SchedulerService(object())._finish(pid, "published", 1, now=NOW)

    run(publish())
    again = parse_ml_command(f"tecnologia | Fone | 85,00 | {LINK}", photo_file_id=PHOTO, now=NOW)
    reply = run(agent.add_manual_offer(again, now=NOW + timedelta(days=2)))
    assert reply.startswith("Não agendei") and "cooldown" in reply
    assert len(run(_all(ScheduledPost))) == 1


def test_oferta_manual_com_aprovacao(fresh_db, monkeypatch):
    import core.agent as agent_mod

    monkeypatch.setattr(agent_mod.settings, "require_approval", True)
    entry = parse_ml_command(f"pet | Cama | 59,90 | {SHORT}", photo_file_id=PHOTO, now=NOW)
    assert "aguardando aprovação" in run(_agent().add_manual_offer(entry, now=NOW))
    assert [p.status for p in run(_all(ScheduledPost))] == ["awaiting_approval"]


def test_comando_ml_pelo_bot_com_foto(fresh_db):
    agent = _agent()
    update = {"update_id": 1, "message": {
        "chat": {"id": int(ADMIN)},
        "caption": f"/ml tecnologia | Fone | 89,90 | {LINK}",
        "photo": [{"file_id": "pequena"}, {"file_id": "grande"}],
    }}
    reply = run(agent.admin_bot.handle_update(update))
    assert reply.startswith("✅")
    assert run(_all(ScheduledPost))[0].image_url == "grande"


def test_comando_ml_invalido_responde_erro_e_nao_grava(fresh_db):
    agent = _agent()
    update = {"update_id": 1, "message": {"chat": {"id": int(ADMIN)}, "text": "/ml tecnologia | Fone"}}
    assert run(agent.admin_bot.handle_update(update)).startswith("❌ formato")
    assert run(_all(ScheduledPost)) == [] and run(_all(PriceHistory)) == []


def test_comando_ml_so_do_admin(fresh_db):
    agent = _agent()
    update = {"update_id": 1, "message": {"chat": {"id": 999}, "text": f"/ml tecnologia | Fone | 9 | {LINK}"}}
    assert run(agent.admin_bot.handle_update(update)) is None
    assert run(_all(ScheduledPost)) == []


# --- Tarefa 3: id estável (MLB informado) para links meli.la ---

SHORT_B = "https://meli.la/9ZzYyXx"
ANUNCIO = "https://produto.mercadolivre.com.br/MLB-987654321-fone-bluetooth-x-_JM"


@pytest.mark.parametrize("campo", ["mlb MLB123456789", "mlb MLB-123456789", "MLB mlb123456789", "mlb  mlb-123456789"])
def test_campo_mlb_define_o_id(campo):
    e = parse_ml_command(f"tecnologia | Fone | 89,90 | {SHORT} | {campo}", photo_file_id=PHOTO, now=NOW)
    assert e.offer.item_id == "MLB123456789"
    assert e.offer.link_product == SHORT  # o link de afiliado continua sendo o do post
    assert e.id_from_hash is False


def test_url_do_anuncio_define_o_id_sem_virar_imagem():
    e = parse_ml_command(f"tecnologia | Fone | 89,90 | {SHORT} | {ANUNCIO}", photo_file_id=PHOTO, now=NOW)
    assert (e.offer.item_id, e.offer.image, e.offer.link_product) == ("MLB987654321", PHOTO, SHORT)


@pytest.mark.parametrize("img", [
    "https://http2.mlstatic.com/D_NQ_NP_foto.webp",
    "https://cdn.exemplo.com.br/produtos/foto.JPG",
    "https://cdn.exemplo.com.br/produtos/foto.png?v=2",
])
def test_url_de_imagem_continua_imagem(img):
    e = parse_ml_command(f"tecnologia | Fone | 89,90 | {SHORT} | {img}", now=NOW)
    assert e.offer.image == img
    assert e.id_from_hash is True


@pytest.mark.parametrize("url", ["https://www.mercadolivre.com.br/ofertas", "https://exemplo.com/pagina"])
def test_url_https_ambigua_da_erro_claro(url):
    with pytest.raises(ManualEntryError, match="não parece imagem nem anúncio"):
        parse_ml_command(f"tecnologia | Fone | 89,90 | {SHORT} | {url}", photo_file_id=PHOTO, now=NOW)


def test_mlb_invalido_da_erro():
    with pytest.raises(ManualEntryError, match="MLB"):
        parse_ml_command(f"tecnologia | Fone | 89,90 | {SHORT} | mlb 12345", photo_file_id=PHOTO, now=NOW)


def test_link_meli_la_sem_mlb_usa_hash():
    e = parse_ml_command(f"tecnologia | Fone | 89,90 | {SHORT}", photo_file_id=PHOTO, now=NOW)
    assert e.offer.item_id.startswith("link-") and e.id_from_hash is True


def test_dois_links_meli_la_com_mesmo_mlb_compartilham_historico_e_cooldown(fresh_db):
    agent = _agent()
    a = parse_ml_command(f"tecnologia | Fone X | 89,90 | {SHORT} | mlb MLB555666777", photo_file_id=PHOTO, now=NOW)
    assert run(agent.add_manual_offer(a, now=NOW)).startswith("✅")

    async def publish():
        from core.scheduler import SchedulerService

        async with AsyncSession(engine) as s:
            ids = (await s.execute(select(ScheduledPost.id))).scalars().all()
        for pid in ids:
            await SchedulerService(object())._finish(pid, "published", 1, now=NOW)

    run(publish())
    b = parse_ml_command(f"tecnologia | Fone X | 87,00 | {SHORT_B} | mlb MLB-555666777", photo_file_id=PHOTO, now=NOW)
    reply = run(agent.add_manual_offer(b, now=NOW + timedelta(days=1)))
    assert "cooldown" in reply
    obs = run(_all(PriceHistory))
    assert {o.product_id for o in obs} == {"MLB555666777"} and len(obs) == 2


def test_resposta_avisa_quando_falta_mlb(fresh_db):
    e = parse_ml_command(f"tecnologia | Fone | 89,90 | {SHORT}", photo_file_id=PHOTO, now=NOW)
    reply = run(_agent().add_manual_offer(e, now=NOW))
    assert reply.startswith("✅")
    assert "⚠️ Sem código MLB: o histórico de preço deste produto fica preso a este link." in reply
    e2 = parse_ml_command(f"tecnologia | Fone | 89,90 | {SHORT} | mlb MLB123456789", photo_file_id=PHOTO, now=NOW)
    assert "Sem código MLB" not in run(_agent().add_manual_offer(e2, now=NOW + timedelta(days=30)))


def test_aviso_de_provavel_repeticao_sem_bloquear(fresh_db):
    agent = _agent()
    a = parse_ml_command(f"tecnologia | Fone Bluetooth X Preto | 89,90 | {SHORT}", photo_file_id=PHOTO, now=NOW)
    run(agent.add_manual_offer(a, now=NOW))
    first_id = run(_all(ScheduledPost))[0].id
    b = parse_ml_command(f"tecnologia | Fone Bluetooth X Preto Original | 85,00 | {SHORT_B}",
                         photo_file_id=PHOTO, now=NOW)
    reply = run(agent.add_manual_offer(b, now=NOW + timedelta(hours=2)))
    assert reply.startswith("✅")  # não bloqueia
    assert f"parece o mesmo produto do post #{first_id}" in reply
    assert len(run(_all(ScheduledPost))) == 2


# --- validação reforçada (relatório de testes) ---

@pytest.mark.parametrize("url", [
    r"https://evil.com\@mercadolivre.com.br/x?matt_tool=1",
    r"https://evil.com\.meli.la/x",
    "https://user:pw@meli.la/x",
    "https://meli.la:8443/x",
    "https://meli.la/a b",
])
def test_link_com_truque_de_host_e_recusado(url):
    with pytest.raises(ManualEntryError, match="link não permitido"):
        validate_link(url)


def test_link_cru_do_anuncio_e_recusado_e_meli_la_aceito():
    with pytest.raises(ManualEntryError, match="link do anúncio"):
        validate_link("https://produto.mercadolivre.com.br/MLB-1234567890-fone-_JM")
    assert validate_link("https://meli.la/1AbCdEf") == "https://meli.la/1AbCdEf"


def test_utm_no_fragmento_e_recusado():
    with pytest.raises(ManualEntryError, match="rastreio"):
        validate_link("https://meli.la/abc#utm_source=x")


def test_link_longo_demais_e_recusado():
    with pytest.raises(ManualEntryError, match="muito longo"):
        validate_link("https://meli.la/" + "a" * 400)


def test_preco_que_arredonda_para_zero_e_recusado():
    with pytest.raises(ManualEntryError, match="maior que zero"):
        parse_price("0,001")


def test_validade_sem_ano_vira_o_ano_seguinte_na_virada():
    from services.marketplaces.manual import parse_validity

    now = datetime(2026, 12, 29, 15, 0, tzinfo=UTC)
    dt = parse_validity("05/01", now)
    assert (dt.year, dt.month, dt.day) == (2027, 1, 6)  # 05/01 23:59 em São Paulo = 06/01 02:59 UTC


def test_29_de_fevereiro_sem_ano_usa_o_proximo_ano_bissexto():
    from services.marketplaces.manual import parse_validity

    dt = parse_validity("29/02 12:00", datetime(2027, 6, 1, tzinfo=UTC))
    assert (dt.year, dt.month, dt.day) == (2028, 2, 29)


def test_data_iso_sem_hora_vale_ate_23_59():
    from services.marketplaces.manual import parse_validity

    assert parse_validity("2026-12-31", NOW) == parse_validity("31/12/2026", NOW)


def test_validade_distante_demais_e_recusada():
    with pytest.raises(ManualEntryError, match="distante"):
        parse_ml_command(f"tecnologia | Fone | 89,90 | {LINK} | FONE10 até 31/12/2999", photo_file_id=PHOTO, now=NOW)
