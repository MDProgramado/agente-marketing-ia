"""Pista relâmpago: scheduler e agente, com tempo mockado (sem relógio real)."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.scheduler as sched_mod
from config.settings import engine
from core.scheduler import SchedulerService
from models.db import ScheduledPost
from models.offer import Offer
from services.marketplaces.base import MarketplaceAdapter
from services.marketplaces.shopee import ShopeeAdapter, offer_from_shopee

TEC = "-100tec"
# 15:00 UTC = 12:00 em São Paulo (dentro da janela 8–22).
NOW = datetime(2026, 11, 27, 15, 0, tzinfo=UTC)


class FakeTelegram:
    def __init__(self):
        self.sent: list[str] = []

    async def send_photo(self, chat_id, photo_url, caption):
        self.sent.append(caption)
        return len(self.sent)

    async def send_message(self, chat_id, text):
        return await self.send_photo(chat_id, "", text)


async def _add(name, *, kind="regular", ends_in=None, created=NOW, status="pending", sending_at=None):
    async with AsyncSession(engine) as s:
        post = ScheduledPost(
            product_name=name, channel_id=TEC, niche="tecnologia", image_url="https://cdn/x.jpg",
            caption=name, scheduled_time=created, created_at=created, status=status, sending_at=sending_at,
            deal_kind=kind, deal_ends_at=(NOW + ends_in) if ends_in is not None else None,
        )
        s.add(post)
        await s.commit()
        await s.refresh(post)
        return post.id


async def _status():
    async with AsyncSession(engine) as s:
        return {p.product_name: p.status for p in (await s.execute(select(ScheduledPost))).scalars()}


def run(coro):
    return asyncio.run(coro)


# --- scheduler ---

def test_relampago_tem_prioridade_sobre_a_fila_normal(fresh_db):
    run(_add("normal antigo", created=NOW - timedelta(hours=2)))
    run(_add("flash", kind="flash", ends_in=timedelta(hours=2)))
    tg = FakeTelegram()
    run(SchedulerService(tg).process_pending_posts(NOW))
    assert tg.sent == ["flash"]


def test_relampago_que_acaba_primeiro_sai_primeiro(fresh_db):
    run(_add("acaba em 3h", kind="flash", ends_in=timedelta(hours=3)))
    run(_add("acaba em 1h", kind="flash", ends_in=timedelta(hours=1)))
    tg = FakeTelegram()
    run(SchedulerService(tg).process_pending_posts(NOW))
    assert tg.sent == ["acaba em 1h"]


@pytest.mark.parametrize(("ends_in", "esperado"), [
    (timedelta(minutes=29), "expired"),
    (timedelta(minutes=30), "published"),
    (timedelta(minutes=-5), "expired"),
])
def test_relampago_so_sai_com_30_min_restantes(fresh_db, ends_in, esperado):
    run(_add("flash", kind="flash", ends_in=ends_in))
    run(SchedulerService(FakeTelegram()).process_pending_posts(NOW))
    assert run(_status()) == {"flash": esperado}


def test_relampago_expira_pelo_fim_e_nao_pelo_ttl(fresh_db, monkeypatch):
    monkeypatch.setattr(sched_mod.settings, "pending_ttl_hours", 24)
    # Criado há 30h (normal já teria expirado), mas a oferta vai até amanhã.
    run(_add("flash velho", kind="flash", ends_in=timedelta(hours=20), created=NOW - timedelta(hours=30)))
    run(_add("normal velho", created=NOW - timedelta(hours=30)))
    tg = FakeTelegram()
    run(SchedulerService(tg).process_pending_posts(NOW))
    assert run(_status()) == {"flash velho": "published", "normal velho": "expired"}


def test_relampago_fica_fora_do_limite_normal_e_tem_limite_proprio(fresh_db, monkeypatch):
    monkeypatch.setattr(sched_mod.settings, "max_posts_per_channel_per_day", 1)
    monkeypatch.setattr(sched_mod.settings, "min_minutes_between_posts", 60)
    monkeypatch.setattr(sched_mod.settings, "flash_max_posts_per_day", 2)
    # Fila normal já esgotada hoje (1 publicado agora há pouco).
    run(_add("normal publicado", status="published", sending_at=NOW - timedelta(minutes=5)))
    for i in range(3):
        run(_add(f"flash {i}", kind="flash", ends_in=timedelta(hours=5 + i)))
    run(_add("normal na fila"))
    tg = FakeTelegram()
    svc = SchedulerService(tg)
    for minutes in (0, 10, 20, 30):
        run(svc.process_pending_posts(NOW + timedelta(minutes=minutes)))
    # 2 relâmpagos (limite próprio), mesmo com a fila normal no limite; o 3º espera.
    assert tg.sent == ["flash 0", "flash 1"]
    status = run(_status())
    assert status["flash 2"] == "pending" and status["normal na fila"] == "pending"


def test_relampago_nao_conta_no_intervalo_da_fila_normal(fresh_db, monkeypatch):
    monkeypatch.setattr(sched_mod.settings, "min_minutes_between_posts", 60)
    run(_add("flash", kind="flash", ends_in=timedelta(hours=3)))
    run(_add("normal"))
    tg = FakeTelegram()
    svc = SchedulerService(tg)
    run(svc.process_pending_posts(NOW))
    run(svc.process_pending_posts(NOW + timedelta(minutes=10)))
    assert tg.sent == ["flash", "normal"]


def test_relampago_respeita_janela_de_horario(fresh_db):
    run(_add("flash", kind="flash", ends_in=timedelta(hours=30), created=NOW - timedelta(hours=10)))
    tg = FakeTelegram()
    madrugada = datetime(2026, 11, 27, 6, tzinfo=UTC)  # 03:00 em São Paulo
    run(SchedulerService(tg).process_pending_posts(madrugada))
    assert tg.sent == []


# --- agente ---

class FlashAdapter(MarketplaceAdapter):
    source = "mercadolivre"
    supports_flash = True

    def __init__(self, offers):
        self.offers = offers
        self.links = []

    async def search_offers(self, keyword, limit=20):
        return []

    async def get_offer(self, item_id, shop_id=None):
        raise NotImplementedError

    async def make_affiliate_link(self, offer, sub_ids):
        self.links.append(sub_ids)
        return f"https://ml.example/{offer.item_id}"

    async def search_flash_offers(self, limit=20):
        return self.offers


def _flash(item_id, ends_in, **kw):
    base = dict(
        source="mercadolivre", item_id=item_id, title="Fone bluetooth sem fio", image="https://cdn/x.jpg",
        link_product=f"https://produto.mercadolivre.com.br/{item_id}", price_now=50.0,
        sales=5000, rating=4.8, discount_pct=60, commission=5.0,
        deal_kind="flash", deal_ends_at=NOW + ends_in,
    )
    return Offer(**{**base, **kw})


def _agent(adapter):
    from core.agent import MarketingAgent
    from tests.test_agent_dry_run import FakeCaption

    agent = MarketingAgent.__new__(MarketingAgent)
    agent.marketplace = adapter
    agent.caption = FakeCaption()
    return agent


def test_agente_agenda_relampago_com_tempo_suficiente(fresh_db):
    adapter = FlashAdapter([
        _flash("1", timedelta(hours=2)),
        _flash("2", timedelta(minutes=20), title="Fone bluetooth outro"),
    ])
    agent = _agent(adapter)
    assert run(agent.run_flash(now=NOW)) == 1

    async def posts():
        async with AsyncSession(engine) as s:
            return (await s.execute(select(ScheduledPost))).scalars().all()

    (post,) = run(posts())
    assert (post.deal_kind, post.source, post.niche, post.status) == (
        "flash", "mercadolivre", "grupo_tecnologia", "pending",
    )
    assert post.deal_ends_at.replace(tzinfo=UTC) == NOW + timedelta(hours=2)


def test_agente_ignora_oferta_nao_relampago_na_pista_relampago(fresh_db):
    regular = Offer(source="mercadolivre", item_id="9", title="Fone bluetooth", image="i",
                    link_product="l", price_now=1)
    agent = _agent(FlashAdapter([regular]))
    assert run(agent.run_flash(now=NOW)) == 0


def test_shopee_nao_tem_pista_relampago():
    adapter = ShopeeAdapter.__new__(ShopeeAdapter)
    assert adapter.supports_flash is False
    agent = _agent(adapter)
    assert run(agent.run_flash(now=NOW)) == 0
    run(agent.flash_loop())  # retorna na hora, sem loop infinito


def test_periodo_da_shopee_e_comissao_nao_relampago():
    sem_fim = offer_from_shopee({"itemId": "1", "productName": "x", "periodEndTime": 32503593599})  # 2999-12-31
    assert sem_fim.commission_ends_at is None
    com_fim = offer_from_shopee({"itemId": "1", "productName": "x", "periodEndTime": 1767225600})  # 2026-01-01
    assert com_fim.commission_ends_at == datetime(2026, 1, 1, tzinfo=UTC)
    for offer in (sem_fim, com_fim):
        assert offer.deal_kind == "regular" and offer.deal_ends_at is None


def test_niche_for_roteia_pelo_titulo():
    from core.agent import MarketingAgent

    # Devolve a categoria (config/routing.py); os grupos saem dela.
    assert MarketingAgent.niche_for(_flash("1", timedelta(hours=1))) == "eletronicos"
    assert MarketingAgent.niche_for(_flash("1", timedelta(hours=1), title="Coisa aleatória xyz")) is None


def test_relampago_grava_observacao_de_preco(fresh_db):
    from services.price_history import get_observations, local_day

    adapter = FlashAdapter([_flash("1", timedelta(hours=2))])
    run(_agent(adapter).run_flash(now=NOW))
    o = adapter.offers[0]
    assert run(get_observations(o.source, o.item_id, today=local_day(NOW + timedelta(days=1))))


def test_fim_da_relampago_com_fuso_e_gravado_em_utc(fresh_db):
    """13:00-03:00 é 16:00 UTC; o SQLite descarta o fuso, então gravamos em UTC."""
    from datetime import timezone

    brt = timezone(timedelta(hours=-3))
    ends = (NOW + timedelta(hours=2)).astimezone(brt)
    adapter = FlashAdapter([_flash("1", timedelta(0), deal_ends_at=ends)])
    assert run(_agent(adapter).run_flash(now=NOW)) == 1

    async def stored():
        async with AsyncSession(engine) as s:
            return (await s.execute(select(ScheduledPost))).scalars().one().deal_ends_at

    assert run(stored()).replace(tzinfo=UTC) == NOW + timedelta(hours=2)
    run(SchedulerService(object()).expire_stale(NOW + timedelta(hours=1)))

    async def status():
        async with AsyncSession(engine) as s:
            return (await s.execute(select(ScheduledPost))).scalars().one().status

    assert run(status()) != "expired"
