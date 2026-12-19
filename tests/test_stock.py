"""Estoque por grupo (core/stock.py): buscar em lote, publicar aos poucos. Sem rede."""
from __future__ import annotations

import asyncio
import string
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.operator as op
from config.routing import GROUP_SEARCHES, GROUPS
from config.settings import engine, settings
from core import rotation
from core.on_demand import offer_to_json
from core.stock import LAST_CYCLE_KEY, StockJob, _read_times
from models.db import AppState, ScheduledPost, SentProduct, StockCandidate
from tests.test_agent_dry_run import _make_agent
from tests.test_on_demand import FakeML, FakeShopee, offer

# 08:00 em São Paulo.
MORNING = datetime(2026, 12, 10, 11, 0, tzinfo=UTC)
ALL = {g: f"-100{i}" for i, g in enumerate(GROUPS)}


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def stock_env(fresh_db, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", dict(ALL))
    monkeypatch.setattr(settings, "discovery_sources", ["shopee"])
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 30)
    monkeypatch.setattr(settings, "max_posts_per_channel_per_day", 80)
    monkeypatch.setattr(settings, "posting_hours_start", 8)
    monkeypatch.setattr(settings, "posting_hours_end", 23)
    monkeypatch.setattr(settings, "timezone", "America/Sao_Paulo")
    monkeypatch.setattr(settings, "ciclo_modo", "estoque")


def _agent(shopee=None, ml=None):
    agent, _ = _make_agent([])
    agent.marketplace = shopee or FakeShopee([])
    agent.extra_adapters = {"mercadolivre": ml} if ml else {}
    return agent, StockJob(agent)


def _title(i: int) -> str:
    """Títulos bem diferentes entre si (o filtro de quase duplicado não junta)."""
    letters = string.ascii_lowercase
    words = ["".join(letters[(i * 7 + k * 3 + j) % 26] for j in range(6)) for k in range(3)]
    return f"Coleira {' '.join(words)} {i}"


async def _put(group: str, item_id: str, score: int = 90, now=MORNING, ttl_hours=24, **kw) -> int:
    o = offer(item_id, kw.pop("title", _title(int(item_id) if item_id.isdigit() else 0)), **kw)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        row = StockCandidate(source=o.source, item_id=o.item_id, group=group, category="pet", offer=offer_to_json(o),
                             score=score, price=o.price_now, created_at=now,
                             expires_at=now + timedelta(hours=ttl_hours))
        s.add(row)
        await s.commit()
        return row.id


async def _rows(model):
    async with AsyncSession(engine) as s:
        return (await s.execute(select(model).order_by(model.id))).scalars().all()


async def _publish_pending(now):
    """O scheduler: o que está pendente no Telegram sai agora."""
    async with AsyncSession(engine) as s:
        await s.execute(update(ScheduledPost).where(
            ScheduledPost.status == "pending", ScheduledPost.destination == "telegram",
        ).values(status="published", sending_at=now, posted_at=now))
        await s.commit()


async def _fill_stock(groups, per_group, now=MORNING):
    n = 1000
    for group in groups:
        for _ in range(per_group):
            n += 1
            await _put(group, str(n), now=now)


# --- ciclo de busca ---

def test_escolhe_o_grupo_mais_atrasado(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 2)
    monkeypatch.setattr(settings, "searches_per_cycle", 2)
    monkeypatch.setattr(settings, "max_searches_per_cycle", 2)
    run(_fill_stock([g for g in GROUPS if g != "grupo_pet"], 2))
    shopee = FakeShopee([])
    _, job = _agent(shopee)
    run(job.run_cycle(now=MORNING))
    assert len(shopee.keywords) == 2
    assert set(shopee.keywords) <= {r.query for r in job.rules_for("grupo_pet", "shopee")}
    assert set(run(_read_times(op.STOCK_SEARCH_PREFIX))) == {"grupo_pet"}


def test_empate_vai_para_o_grupo_ha_mais_tempo_sem_busca(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "searches_per_cycle", 1)
    monkeypatch.setattr(settings, "max_searches_per_cycle", 1)

    async def searched_before():
        # Ninguém atrasado (todos com busca há menos de 6 h): todos com estoque 0, decide o tempo.
        async with AsyncSession(engine) as s:
            for group in GROUPS:
                when = MORNING - timedelta(hours=2) if group == "grupo_eletrodomesticos" else MORNING
                s.add(AppState(key=f"{op.STOCK_SEARCH_PREFIX}{group}", value=when.isoformat()))
            await s.commit()

    run(searched_before())
    shopee = FakeShopee([])
    _, job = _agent(shopee)
    run(job.run_cycle(now=MORNING + timedelta(hours=1)))
    eletro = {r.query for r in job.rules_for("grupo_eletrodomesticos", "shopee")}
    assert shopee.keywords and shopee.keywords[0] in eletro


def test_busca_vira_candidata_por_grupo_sem_publicar(stock_env, caplog_loguru):
    shopee = FakeShopee([offer("1", "Ração Premium Para Cães Adultos 15kg")])
    _, job = _agent(shopee)
    with_pet_first = run(job.run_cycle(now=MORNING))
    rows = run(_rows(StockCandidate))
    # A categoria pet leva ao grupo_pet e ao grupo_casa: uma candidata por grupo.
    assert {(r.item_id, r.group) for r in rows} == {("1", "grupo_pet"), ("1", "grupo_casa")}
    assert with_pet_first == 2
    assert run(_rows(ScheduledPost)) == []  # nada publicado, nem link de afiliado
    assert "📦 Grupo " in caplog_loguru.text and "candidatas novas, estoque" in caplog_loguru.text


def test_a_mesma_oferta_de_novo_renova_a_candidata(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    shopee = FakeShopee([offer("1", "Ração Premium Para Cães Adultos 15kg", price_now=99.9)])
    _, job = _agent(shopee)
    run(job.run_cycle(now=MORNING))
    shopee.offers = [offer("1", "Ração Premium Para Cães Adultos 15kg", price_now=89.9)]
    assert run(job.run_cycle(now=MORNING + timedelta(hours=1))) == 0
    [row] = run(_rows(StockCandidate))
    assert row.price == 89.9 and row.expires_at.replace(tzinfo=UTC) == MORNING + timedelta(hours=25)


def test_rodizio_persistente_dentro_do_grupo(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    monkeypatch.setattr(settings, "searches_per_cycle", 1)
    keywords = [r.query for r in StockJob(_make_agent([])[0]).rules_for("grupo_pet", "shopee")]
    seen = []
    for i in range(len(keywords)):
        shopee = FakeShopee([])
        _, job = _agent(shopee)  # agente novo a cada ciclo: só o banco lembra
        run(job.run_cycle(now=MORNING + timedelta(hours=i)))
        seen += shopee.keywords
    assert sorted(seen) == sorted(keywords)
    # Uma busca por ciclo: a busca do grupo e a da categoria se alternam de um ciclo para o outro.
    own = set(GROUP_SEARCHES["grupo_pet"]["shopee"])
    assert [k in own for k in seen] == [i % 2 == 0 for i in range(len(seen))]


def test_alterna_shopee_e_mercado_livre(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    monkeypatch.setattr(settings, "discovery_sources", ["shopee", "mercadolivre"])
    shopee, ml = FakeShopee([]), FakeML([])
    _, job = _agent(shopee, ml)
    run(job.run_cycle(now=MORNING))
    # O pet só tem uma categoria no ML: a segunda vez do ML vira busca da Shopee, sem repetir a página.
    assert len(shopee.keywords) == 3 and ml.calls == [("categoria", "MLB1071")]


def test_fonte_que_comeca_alterna_entre_ciclos(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    monkeypatch.setattr(settings, "discovery_sources", ["shopee", "mercadolivre"])
    monkeypatch.setattr(settings, "searches_per_cycle", 1)
    sources = []
    for i in range(4):
        shopee, ml = FakeShopee([]), FakeML([])
        _, job = _agent(shopee, ml)
        run(job.run_cycle(now=MORNING + timedelta(hours=i)))
        sources += ["shopee"] * len(shopee.keywords) + ["mercadolivre"] * len(ml.calls)
    assert sources == ["shopee", "mercadolivre", "shopee", "mercadolivre"]


def test_a_mesma_busca_nao_roda_duas_vezes_no_ciclo(stock_env, monkeypatch):
    # O grupo_casa recebe as buscas da categoria pet, que o grupo_pet já fez neste ciclo.
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1", "grupo_casa": "-2"})
    monkeypatch.setattr(settings, "searches_per_cycle", 100)
    monkeypatch.setattr(settings, "max_searches_per_cycle", 200)
    shopee = FakeShopee([])
    _, job = _agent(shopee)
    run(job.run_cycle(now=MORNING))
    every = {r.query for g in ("grupo_pet", "grupo_casa") for r in job.rules_for(g, "shopee")}
    assert len(shopee.keywords) == len(set(shopee.keywords)) == len(every)


def test_grupo_sem_categoria_ativa_nao_trava_o_ciclo(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1", "grupo_casa": "-2"})
    shopee = FakeShopee([])
    _, job = _agent(shopee)
    original = job.categories_for
    monkeypatch.setattr(job, "categories_for", lambda g: [] if g == "grupo_pet" else original(g))
    run(job.run_cycle(now=MORNING))
    assert shopee.keywords  # o grupo_casa buscou
    assert not set(shopee.keywords) - {r.query for r in job.rules_for("grupo_casa", "shopee")}


def test_dry_run_nao_grava(stock_env):
    shopee = FakeShopee([offer("1", "Ração Premium Para Cães Adultos 15kg")])
    _, job = _agent(shopee)
    assert run(job.run_cycle(dry_run=True, now=MORNING)) >= 1
    assert run(_rows(StockCandidate)) == []

    async def keys():
        async with AsyncSession(engine) as s:
            return [k for k in (await s.execute(select(AppState.key))).scalars()
                    if k.startswith((rotation.PREFIX, op.STOCK_SEARCH_PREFIX))]

    assert run(keys()) == []  # nem o rodízio nem a última busca


def test_filtros_e_dedup_na_busca(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})

    async def sent_recently():
        async with AsyncSession(engine) as s:
            s.add(SentProduct(item_id="2@grupo_pet", product_name="x", last_sent_at=MORNING - timedelta(days=1),
                              last_sent_price=50.0))
            await s.commit()

    run(sent_recently())
    shopee = FakeShopee([
        offer("1", "Ração Premium Para Cães Adultos 15kg"),
        offer("2", "Arranhador Para Gato Torre 3 Andares"),  # enviado ontem: cooldown
        offer("3", "Tapete Higiênico Para Cães 30un", discount_pct=5),  # abaixo do desconto mínimo
        offer("4", "Fonte Para Gato Elétrica", sales=1, rating=1.0, discount_pct=15, commission=0.1),  # score
        offer("5", "Cama Pet Redonda", image=None),
    ])
    _, job = _agent(shopee)
    run(job.run_cycle(now=MORNING))
    assert [r.item_id for r in run(_rows(StockCandidate))] == ["1"]


# --- buscas próprias dos grupos e garantia mínima ---

def _searched_hours_ago(hours_by_group: dict[str, float], now=MORNING):
    async def go():
        async with AsyncSession(engine) as s:
            for group, hours in hours_by_group.items():
                s.add(AppState(key=f"{op.STOCK_SEARCH_PREFIX}{group}",
                               value=(now - timedelta(hours=hours)).isoformat()))
            await s.commit()

    run(go())


def test_ciclo_comeca_pelas_buscas_do_grupo_e_alterna_com_as_categorias(stock_env, monkeypatch, caplog_loguru):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    shopee = FakeShopee([])
    _, job = _agent(shopee)
    run(job.run_cycle(now=MORNING))
    own = set(GROUP_SEARCHES["grupo_pet"]["shopee"])
    assert [k in own for k in shopee.keywords] == [True, False, True, False]
    assert not set(shopee.keywords) - {r.query for r in job.rules_for("grupo_pet", "shopee")}
    assert f"🔁 Rodízio: busca do grupo_pet / {shopee.keywords[0]} (última vez: nunca)" in caplog_loguru.text


def test_busca_do_grupo_repetida_na_categoria_roda_uma_vez_so():
    job = StockJob(_make_agent([])[0])
    own = {r.query for r in job.own_rules("grupo_pet", "shopee")}
    others = [r.query for r in job.category_rules("grupo_pet", "shopee")]
    assert "ração" in own and "ração" not in others and "arranhador para gato" in others


def test_cada_grupo_busca_ao_menos_uma_vez_em_7_ciclos(stock_env, monkeypatch):
    # Um grupo por ciclo. O grupo_pet não acha nada e fica sempre o mais atrasado:
    # sem a garantia mínima, só ele buscaria.
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 2)
    monkeypatch.setattr(settings, "searches_per_cycle", 1)
    monkeypatch.setattr(settings, "max_searches_per_cycle", 1)
    run(_fill_stock([g for g in GROUPS if g != "grupo_pet"], 2))
    for i in range(7):
        _, job = _agent(FakeShopee([]))
        run(job.run_cycle(now=MORNING + timedelta(hours=i)))
    assert set(run(_read_times(op.STOCK_SEARCH_PREFIX))) == set(GROUPS)


@pytest.mark.parametrize(("casa_hours_ago", "searched"), [(7, "grupo_casa"), (5, "grupo_pet")])
def test_garantia_minima_vence_o_grupo_mais_atrasado(stock_env, monkeypatch, caplog_loguru, casa_hours_ago,
                                                      searched):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1", "grupo_casa": "-2"})
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 2)
    monkeypatch.setattr(settings, "searches_per_cycle", 1)
    monkeypatch.setattr(settings, "max_searches_per_cycle", 1)
    monkeypatch.setattr(settings, "group_max_hours_without_search", 6)
    run(_fill_stock(["grupo_casa"], 2))  # casa com o estoque cheio; pet vazio (o mais atrasado)
    _searched_hours_ago({"grupo_pet": 1, "grupo_casa": casa_hours_ago})
    _, job = _agent(FakeShopee([]))
    run(job.run_cycle(now=MORNING))
    last = run(_read_times(op.STOCK_SEARCH_PREFIX))
    assert [g for g, when in last.items() if when == MORNING] == [searched]
    assert ("sem busca há mais de 6 h" in caplog_loguru.text) == (searched == "grupo_casa")


@pytest.mark.parametrize(("full", "max_searches", "searched"), [
    # Entre os atrasados, o mais antigo (o casa, cheio), não o mais vazio (o mulher).
    (["grupo_casa", "grupo_pet"], 1, {"grupo_casa"}),
    # Atrasado busca mesmo cheio, ainda que não seja o primeiro.
    (["grupo_casa", "grupo_mulher", "grupo_pet"], 2, {"grupo_casa", "grupo_mulher"}),
])
def test_atrasados_vao_do_mais_antigo_e_buscam_mesmo_cheios(stock_env, monkeypatch, full, max_searches, searched):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_mulher": "-1", "grupo_casa": "-2", "grupo_pet": "-3"})
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 2)
    monkeypatch.setattr(settings, "searches_per_cycle", 1)
    monkeypatch.setattr(settings, "max_searches_per_cycle", max_searches)
    run(_fill_stock(full, 2))
    _searched_hours_ago({"grupo_casa": 9, "grupo_mulher": 7, "grupo_pet": 1})
    _, job = _agent(FakeShopee([]))
    run(job.run_cycle(now=MORNING))
    last = run(_read_times(op.STOCK_SEARCH_PREFIX))
    assert {g for g, when in last.items() if when == MORNING} == searched


def test_quem_buscou_no_ciclo_anterior_nao_esta_atrasado(stock_env, monkeypatch):
    # CYCLE_INTERVAL_HOURS=6: o ciclo anterior foi há mais de 6 h, mas quem buscou nele não
    # passa na frente nem busca cheio; decide a meta.
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_mulher": "-1", "grupo_casa": "-2", "grupo_pet": "-3"})
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 2)
    monkeypatch.setattr(settings, "searches_per_cycle", 1)
    run(_fill_stock(["grupo_casa", "grupo_mulher"], 2))  # o pet está vazio
    _searched_hours_ago({"grupo_casa": 6.1, "grupo_mulher": 6.1, "grupo_pet": 6.1})

    async def previous_cycle():
        async with AsyncSession(engine) as s:
            s.add(AppState(key=LAST_CYCLE_KEY, value=(MORNING - timedelta(hours=6.1)).isoformat()))
            await s.commit()

    run(previous_cycle())
    _, job = _agent(FakeShopee([]))
    run(job.run_cycle(now=MORNING))
    last = run(_read_times(op.STOCK_SEARCH_PREFIX))
    assert {g for g, when in last.items() if when == MORNING} == {"grupo_pet"}
    assert run(_read_times(LAST_CYCLE_KEY)) == {"": MORNING}


def test_busca_do_babys_com_titulo_de_pet_vai_para_o_estoque_do_pets(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1", "grupo_maternidade_auto": "-2"})
    monkeypatch.setattr(settings, "searches_per_cycle", 1)
    monkeypatch.setattr(settings, "max_searches_per_cycle", 1)
    _searched_hours_ago({"grupo_pet": 1})  # neste ciclo só o Babys busca
    shopee = FakeShopee([
        offer("1", "Fralda Descartável Higiênica para Cães Machos Tamanho M"),
        offer("2", "Fralda Pampers Confort Sec Tamanho G 60 Unidades"),
    ])
    _, job = _agent(shopee)
    run(job.run_cycle(now=MORNING))
    assert shopee.keywords[0] in GROUP_SEARCHES["grupo_maternidade_auto"]["shopee"]
    rows = run(_rows(StockCandidate))
    assert {(r.item_id, r.group) for r in rows} == {("1", "grupo_pet"), ("2", "grupo_maternidade_auto")}
    assert next(r.category for r in rows if r.item_id == "1") == "pet"


# --- publicação ---

def test_estoque_vence(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    run(_put("grupo_pet", "1", now=MORNING, ttl_hours=24))
    _, job = _agent()
    assert run(job.publish_tick(now=MORNING + timedelta(hours=25))) == 0
    [row] = run(_rows(StockCandidate))
    assert row.status == "expired" and run(_rows(ScheduledPost)) == []


def test_publica_a_melhor_e_confere_o_dedup_de_novo(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    run(_put("grupo_pet", "1", score=99))
    run(_put("grupo_pet", "2", score=80))

    async def sent_after_search():  # o item 1 saiu por outro caminho depois da busca
        async with AsyncSession(engine) as s:
            s.add(SentProduct(item_id="1@grupo_pet", product_name="x", last_sent_at=MORNING, last_sent_price=99.9))
            await s.commit()

    run(sent_after_search())
    _, job = _agent()
    assert run(job.publish_tick(now=MORNING + timedelta(minutes=5))) == 1
    first, second = run(_rows(StockCandidate))
    assert first.status == "discarded" and "cooldown" in first.reason
    assert second.status == "scheduled"
    [post] = run(_rows(ScheduledPost))
    assert (post.id, post.item_id, post.status, post.niche) == (second.post_id, "2", "pending", "grupo_pet")
    assert post.affiliate_link == "https://s.shopee.com.br/curto1" and post.score is not None


def test_preco_que_subiu_descarta_a_candidata(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    run(_put("grupo_pet", "1", shop_id="9", price_now=99.9))
    shopee = FakeShopee([])

    async def get_offer(item_id, shop_id=None):
        return offer(item_id, _title(1), shop_id=shop_id, price_now=149.9)

    shopee.get_offer = get_offer
    _, job = _agent(shopee)
    assert run(job.publish_tick(now=MORNING)) == 0
    [row] = run(_rows(StockCandidate))
    assert row.status == "discarded" and "R$ 149.90" in row.reason


def test_nao_cria_outro_post_com_o_anterior_pendente(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    run(_put("grupo_pet", "1"))
    run(_put("grupo_pet", "2"))
    _, job = _agent()
    assert run(job.publish_tick(now=MORNING)) == 1
    assert run(job.publish_tick(now=MORNING + timedelta(hours=2))) == 0  # o primeiro ainda não saiu


def test_fora_da_janela_nao_publica(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    run(_put("grupo_pet", "1"))
    _, job = _agent()
    assert run(job.publish_tick(now=MORNING - timedelta(hours=2))) == 0  # 06:00


def test_espacamento_bate_a_meta_dentro_da_janela(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 30)

    async def scenario():
        for i in range(40):
            await _put("grupo_pet", str(i + 1), score=90 - i % 10)
        _, job = _agent()
        created = []
        now = MORNING
        end = MORNING + timedelta(hours=15)  # 23:00
        while now < end + timedelta(hours=1):
            if await job.publish_tick(now=now):
                created.append(now)
            await _publish_pending(now)
            now += timedelta(minutes=5)
        return created

    created = run(scenario())
    assert len(created) == 30
    assert created[0] == MORNING and created[-1] < MORNING + timedelta(hours=15)
    gaps = [b - a for a, b in zip(created, created[1:], strict=False)]
    assert min(gaps) >= timedelta(minutes=25)  # espalhados, não em rajada


def test_estatisticas_por_grupo(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 30)
    run(_put("grupo_pet", "1"))
    run(_put("grupo_pet", "2"))
    _, job = _agent()
    run(job.publish_tick(now=MORNING))
    run(_publish_pending(MORNING))
    run(rotation.mark("shopee", "ração", MORNING))
    stats = run(op.get_stats(now=MORNING + timedelta(minutes=1)))["stock_by_group"]
    assert stats["grupo_pet"]["candidates"] == 1
    assert stats["grupo_pet"]["published_today"] == 1 and stats["grupo_pet"]["target"] == 30


def test_publicadas_hoje_conta_como_a_meta(stock_env, monkeypatch):
    from core.scheduler import FLASH

    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})

    async def posts():
        async with AsyncSession(engine) as s:
            for status, kind in (("published", "regular"), ("unknown", "regular"), ("sending", "regular"),
                                 ("published", FLASH), ("failed", "regular")):
                s.add(ScheduledPost(product_name="x", channel_id="-1", niche="grupo_pet", status=status,
                                    deal_kind=kind, scheduled_time=MORNING, sending_at=MORNING,
                                    posted_at=MORNING if status == "published" else None))
            await s.commit()

    run(posts())
    stats = run(op.get_stats(now=MORNING + timedelta(minutes=1)))["stock_by_group"]
    # Relâmpago não conta; enviado e incerto contam (como em StockJob._today).
    assert stats["grupo_pet"]["published_today"] == 3
    assert run(StockJob._today("-1", MORNING + timedelta(minutes=1)))[0] == 3
    assert op.FLASH_KIND == FLASH


# --- janela e configuração ---

def test_janela_publish_e_nome_antigo(monkeypatch):
    from config.settings import Settings

    for name in ("PUBLISH_START_HOUR", "PUBLISH_END_HOUR", "POSTING_HOURS_START", "POSTING_HOURS_END"):
        monkeypatch.delenv(name, raising=False)
    assert (Settings(_env_file=None).posting_hours_start, Settings(_env_file=None).posting_hours_end) == (8, 23)
    monkeypatch.setenv("POSTING_HOURS_END", "21")
    assert Settings(_env_file=None).posting_hours_end == 21  # o nome antigo ainda vale
    monkeypatch.setenv("PUBLISH_END_HOUR", "20")
    assert Settings(_env_file=None).posting_hours_end == 20  # o novo tem prioridade


@pytest.mark.parametrize(("local_hour", "start", "end", "hours_left"), [
    (8, 8, 23, 15), (22, 8, 23, 1), (23, 20, 2, 3), (1, 20, 2, 1), (5, 0, 0, 19),
])
def test_fim_da_janela(local_hour, start, end, hours_left):
    from core.scheduler import window_end

    now = datetime(2026, 12, 10, local_hour + 3, 0, tzinfo=UTC) if local_hour + 3 < 24 else \
        datetime(2026, 12, 11, local_hour + 3 - 24, 0, tzinfo=UTC)
    assert window_end(now, start, end, "America/Sao_Paulo") - now == timedelta(hours=hours_left)


@pytest.mark.parametrize(("local_hour", "start", "end", "hours_since"), [
    (8, 8, 23, 0), (22, 8, 23, 14), (23, 20, 2, 3), (1, 20, 2, 5), (5, 0, 0, 5), (5, 0, 24, 5),
])
def test_inicio_da_janela(local_hour, start, end, hours_since):
    from core.scheduler import window_start

    now = datetime(2026, 12, 10, local_hour + 3, 0, tzinfo=UTC) if local_hour + 3 < 24 else \
        datetime(2026, 12, 11, local_hour + 3 - 24, 0, tzinfo=UTC)
    assert now - window_start(now, start, end, "America/Sao_Paulo") == timedelta(hours=hours_since)


def test_meta_conta_a_janela_que_vira_a_noite_uma_vez(stock_env, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 10)
    monkeypatch.setattr(settings, "posting_hours_start", 20)
    monkeypatch.setattr(settings, "posting_hours_end", 2)
    evening = MORNING + timedelta(hours=12)  # 20:00 em São Paulo

    async def scenario():
        for i in range(30):
            await _put("grupo_pet", str(i + 1), now=evening)
        _, job = _agent()
        created, now = [], evening
        while now < evening + timedelta(hours=6):  # até as 02:00
            if await job.publish_tick(now=now):
                created.append(now)
            await _publish_pending(now)
            now += timedelta(minutes=5)
        return created

    created = run(scenario())
    assert len(created) == 10  # antes e depois da meia-noite somam na mesma meta


def test_avisa_meta_inalcancavel(monkeypatch, caplog_loguru):
    from core.agent import MarketingAgent

    monkeypatch.setattr(settings, "ciclo_modo", "estoque")
    monkeypatch.setattr(settings, "telegram_target_per_group_per_day", 30)
    monkeypatch.setattr(settings, "max_posts_per_channel_per_day", 80)
    monkeypatch.setattr(settings, "min_minutes_between_posts", 60)
    monkeypatch.setattr(settings, "posting_hours_start", 8)
    monkeypatch.setattr(settings, "posting_hours_end", 23)
    MarketingAgent._warn_unreachable_target()
    assert "inalcançável: no máximo 15" in caplog_loguru.text
    caplog_loguru.stream.truncate(0)
    monkeypatch.setattr(settings, "min_minutes_between_posts", 20)
    MarketingAgent._warn_unreachable_target()
    assert "inalcançável" not in caplog_loguru.stream.getvalue()
    monkeypatch.setattr(settings, "posting_hours_start", 0)
    monkeypatch.setattr(settings, "posting_hours_end", 24)  # o dia todo, não 0 h
    MarketingAgent._warn_unreachable_target()
    assert "inalcançável" not in caplog_loguru.stream.getvalue()


def test_ciclo_modo_direto_usa_o_ciclo_antigo(stock_env, monkeypatch):
    agent, _ = _agent()
    calls = []

    async def old_run(dry_run=False, now=None):
        calls.append("direto")
        return 0

    monkeypatch.setattr(agent, "run", old_run)
    monkeypatch.setattr(settings, "ciclo_modo", "direto")
    run(agent.run_cycle(now=MORNING))
    assert calls == ["direto"] and run(_rows(StockCandidate)) == []


# --- falha passageira ---

def test_falha_passageira_na_conferencia_nao_descarta_o_estoque(stock_env, monkeypatch):
    from services.marketplaces.base import MarketplaceError

    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    for i in (1, 2, 3):
        run(_put("grupo_pet", str(i), score=90 - i, shop_id="9"))
    shopee, calls = FakeShopee([]), []

    async def down(item_id, shop_id=None):
        calls.append(item_id)
        raise MarketplaceError("fora do ar")

    shopee.get_offer = down
    _, job = _agent(shopee)
    assert run(job.publish_tick(now=MORNING)) == 0
    assert run(job.publish_tick(now=MORNING + timedelta(minutes=1))) == 0  # espera 5 min
    assert calls == ["1"] and {r.status for r in run(_rows(StockCandidate))} == {"candidate"}
    run(job.publish_tick(now=MORNING + timedelta(minutes=6)))
    run(job.publish_tick(now=MORNING + timedelta(minutes=12)))  # 3ª falha seguida do item 1
    rows = run(_rows(StockCandidate))
    assert [r.status for r in rows] == ["discarded", "candidate", "candidate"] and "3 falhas" in rows[0].reason

    async def back(item_id, shop_id=None):
        return offer(item_id, _title(int(item_id)), shop_id=shop_id)

    shopee.get_offer = back
    assert run(job.publish_tick(now=MORNING + timedelta(minutes=18))) == 1
    assert [r.status for r in run(_rows(StockCandidate))] == ["discarded", "scheduled", "candidate"]


def test_falha_passageira_no_link_de_afiliado_nao_descarta(stock_env, monkeypatch):
    from services.marketplaces.base import MarketplaceError

    monkeypatch.setattr(settings, "telegram_channels", {"grupo_pet": "-1"})
    run(_put("grupo_pet", "1"))
    shopee = FakeShopee([])

    async def refused(o, sub_ids):
        raise MarketplaceError("fora do ar")

    shopee.make_affiliate_link = refused
    _, job = _agent(shopee)
    assert run(job.publish_tick(now=MORNING)) == 0
    [row] = run(_rows(StockCandidate))
    assert row.status == "candidate"
    shopee.make_affiliate_link = FakeShopee([]).make_affiliate_link
    assert run(job.publish_tick(now=MORNING + timedelta(minutes=6))) == 1
