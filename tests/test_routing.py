"""Grupos de destino, regras de busca e roteamento por grupo (config/routing.py). Sem rede."""
from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
from config import routing
from config.routing import (
    CASA,
    CATEGORIES,
    ELETRODOMESTICOS,
    GROUPS,
    HOMEM,
    MATERNIDADE_AUTO,
    MULHER,
    PET,
    SEARCH_RULES,
    TECNOLOGIA,
    groups_for,
)
from config.settings import LEGACY_KEYS, Settings, settings
from core.coupon_job import niche_from_category
from core.sent import record_sent, sent_key
from models.db import ScheduledPost, SentProduct
from models.offer import Offer
from services.marketplaces.manual import ManualEntryError, parse_ml_command
from services.marketplaces.mercadolivre import MercadoLivreAdapter
from services.marketplaces.shopee import ShopeeAdapter
from services.shopee import ShopeeService
from tests.test_agent_dry_run import NODE, _make_agent

NOW = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)
ALL = {g: f"-100{i}" for i, g in enumerate(GROUPS)}


def run(coro):
    return asyncio.run(coro)


def rules(source: str, query: str) -> list[routing.SearchRule]:
    return [r for r in SEARCH_RULES if r.source == source and r.query == query]


# --- mapeamento -------------------------------------------------------------


def test_exatamente_os_sete_grupos():
    assert list(GROUPS) == [
        "grupo_mulher", "grupo_tecnologia", "grupo_pet", "grupo_homem", "grupo_maternidade_auto", "grupo_casa",
        "grupo_eletrodomesticos",
    ]
    assert set(routing.GROUP_LABELS) == set(GROUPS)


def test_toda_regra_aponta_para_grupos_validos():
    for rule in SEARCH_RULES:
        assert rule.target_groups and set(rule.target_groups) <= set(GROUPS), rule
        if rule.source == "mercadolivre":
            assert re.fullmatch(r"MLB\d+", rule.query), rule
    for cat in CATEGORIES.values():
        for route in cat.routes:
            assert set(route.groups) <= set(GROUPS)


def test_categorias_do_mercado_livre_pedidas():
    ml = {r.query for r in SEARCH_RULES if r.source == "mercadolivre"}
    assert ml == {
        "MLB1384", "MLB420409", "MLB271308", "MLB1648", "MLB1000", "MLB196208", "MLB1574", "MLB1071", "MLB1430",
        "MLB264586", "MLB1276", "MLB1246", "MLB5672", "MLB263532", "MLB5726",
    }
    # MLB1385 e MLB3697, do pedido original, não existem na API do ML.
    assert not ml & {"MLB1385", "MLB3697"}


@pytest.mark.parametrize(("query", "groups"), [
    ("MLB1071", (PET, CASA)),
    ("MLB264586", (MULHER, HOMEM)),
    ("MLB1276", (MULHER, HOMEM)),
    ("MLB1648", (TECNOLOGIA,)),
    ("MLB1000", (TECNOLOGIA,)),
    ("MLB196208", (TECNOLOGIA,)),
    ("MLB1384", (MATERNIDADE_AUTO,)),
    ("MLB420409", (MATERNIDADE_AUTO,)),
    ("MLB271308", (MATERNIDADE_AUTO,)),
    ("MLB263532", (HOMEM, CASA)),
    ("MLB5726", (ELETRODOMESTICOS,)),
])
def test_intersecoes_obrigatorias_no_mercado_livre(query, groups):
    [rule] = rules("mercadolivre", query)
    assert rule.target_groups == groups


def test_pet_da_shopee_vai_para_pet_e_casa():
    pet = [r for r in SEARCH_RULES if r.source == "shopee" and r.category == "pet"]
    assert pet and all(r.target_groups == (PET, CASA) for r in pet)


def test_busca_masculina_da_shopee_traz_relogio_tenis_e_carteira():
    for query in ("relógio masculino", "tênis masculino", "carteira masculina"):
        [rule] = rules("shopee", query)
        assert rule.target_groups == (HOMEM,)


def test_eletrodomesticos_so_no_grupo_proprio():
    assert {r.target_groups for r in SEARCH_RULES if r.category == "eletrodomesticos"} == {(ELETRODOMESTICOS,)}
    assert [k for k in CATEGORIES if ELETRODOMESTICOS in routing.possible_groups(k)] == ["eletrodomesticos"]
    assert "eletrodom" not in GROUPS[CASA].lower()
    assert routing.group_tag(ELETRODOMESTICOS) == "eletrodomesticos"


def test_hardware_perifericos_e_setup_so_no_grupo_de_tecnologia():
    for key in ("informatica", "eletronicos", "setup"):
        cat = CATEGORIES[key]
        assert cat.groups == (TECNOLOGIA,) and cat.routes == ()


def test_todo_grupo_tem_busca_na_shopee_e_no_mercado_livre():
    for source in ("shopee", "mercadolivre"):
        reached = {g for r in SEARCH_RULES if r.source == source for g in routing.possible_groups(r.category)}
        assert reached == set(GROUPS), source


@pytest.mark.parametrize(("category", "title", "groups"), [
    ("saude", "Creatina Monohidratada 300g", (MULHER, HOMEM)),
    ("saude", "Whey Protein Feminino 900g", (MULHER,)),
    ("fitness", "Kit Halteres Masculino 10kg", (HOMEM,)),
    ("fitness", "Legging Fitness Cintura Alta", (MULHER,)),
    ("beleza", "Barbeador Elétrico Philips", (HOMEM,)),
    ("beleza", "Perfume Masculino 100ml", (HOMEM,)),
    ("beleza", "Secador de Cabelo 2000W", (MULHER,)),
    ("automotivo", "Aspirador Automotivo 12V", (MULHER, CASA)),
    ("automotivo", "Espelho Retrovisor para Bebê Banco Traseiro", (MATERNIDADE_AUTO,)),
    ("casa", "Fita LED RGB Gamer 5m", (TECNOLOGIA,)),
    ("casa", "Jogo de Panelas Antiaderente", (CASA,)),
    ("moda", "Tênis Masculino Casual", (HOMEM,)),
    ("moda", "Relógio Masculino Aço Inox", (HOMEM,)),
    ("moda", "Bolsa Feminina Couro", (MULHER,)),
    ("petshop", "Ração Golden 15kg", (PET, CASA)),  # nicho antigo vira categoria
    ("desconhecida", "Qualquer coisa", ()),
])
def test_refino_pelo_titulo(category, title, groups):
    assert groups_for(category, title) == groups


@pytest.mark.parametrize(("category", "title", "groups"), [
    ("saude", "Fantasia Lobisomem", (MULHER, HOMEM)),  # "homem" dentro de outra palavra
    ("beleza", "Barbante Decorativo", (MULHER,)),  # "barba" só como palavra
    ("automotivo", "Bebedouro Portátil para Carro", (MULHER, CASA)),  # "bebe" só como palavra
    ("beleza", "Kit Maquiagem Homem-Aranha Infantil", (MULHER,)),  # personagem não é produto masculino
    ("moda", "Camiseta Homem-Aranha", (MULHER,)),
    ("saude", "Kit Vitaminas Masculino e Feminino", (MULHER, HOMEM)),  # os dois refinos: a soma
    ("moda", "Tênis Unissex Masculino e Feminino", (MULHER,)),
    ("moda", "Tênis Unissex Masculino", (MULHER,)),
    ("moda", "Body Bebê Algodão", (MATERNIDADE_AUTO,)),
    ("moda", "Body Bebê Masculino", (MATERNIDADE_AUTO,)),
    ("fitness", "Whey Protein Isolado", (MULHER, HOMEM)),
    # A busca "tênis masculino" da Shopee também traz unissex, feminino e infantil.
    ("masculino", "Tênis Masculino Casual", (HOMEM,)),
    ("masculino", "Tênis Unissex Masculino e Feminino Academia", (MULHER,)),
    ("masculino", "Relógio Feminino Dourado", (MULHER,)),
    ("masculino", "Tênis Infantil Masculino Luz de LED", (MATERNIDADE_AUTO,)),
    ("masculino", "Barbeador Elétrico Masculino e Feminino", (HOMEM,)),  # cuidado pessoal segue no grupo_homem
    ("masculino", "Máquina de Cortar Cabelo Infantil e Adulto", (HOMEM,)),
])
def test_refino_sem_vazamento(category, title, groups):
    assert groups_for(category, title) == groups


@pytest.mark.parametrize(("title", "category"), [
    ("SSD NVMe 1TB M.2", "informatica"),
    ("Headset Gamer 7.1", "eletronicos"),
    ("Tapete Higiênico para Cães 30un", "pet"),
    ("Creatina Monohidratada 300g", "fitness"),
    ("Cadeirinha para Carro Isofix", "automotivo_bebe"),
    ("Barra de apoio para banheiro", None),  # "para" não conta; sem categoria clara
    ("Kit Organizador Multiuso", None),
    ("Celular", None),  # uma palavra só não decide
    ("Capa Protetora Celular", None),
    ("Capa de Banco Carro Couro", "automotivo"),  # "capa" é genérica, a keyword inteira vale
    ("Mesa Dobrável Portátil Camping", None),  # "mesa" e "cabo" são genéricas
    ("Mini Liquidificador Portátil Recarregável com Cabo USB C", None),  # na dúvida, não vai à tecnologia
    ("Mouse sem fio Gamer RGB", "informatica"),  # 2 palavras em comum
    ("Smartwatch Esportivo", "eletronicos"),  # keyword inteira de uma palavra
])
def test_categoria_pelo_titulo(title, category):
    assert routing.category_for_title(title, GROUPS) == category


@pytest.mark.parametrize(("title", "category", "groups"), [
    ("Cordão Para Celular Ajustável Alça", "eletronicos", (TECNOLOGIA,)),
    ("Suporte Celular Carro Magnético", "automotivo", (MULHER, CASA)),
    ("Suporte Celular Mesa Articulado", "eletronicos", (TECNOLOGIA,)),
    ("Cabo USB-C Turbo 2m", "eletronicos", (TECNOLOGIA,)),
    ("Air Fryer 4L Mondial", "eletrodomesticos", (ELETRODOMESTICOS,)),
    ("Chuteira Society", "esporte", (HOMEM,)),
    ("Relógio Masculino e Feminino Digital Casio", "masculino", (MULHER,)),
    ("Relógio Masculino Infantil Digital", "masculino", (MATERNIDADE_AUTO,)),
    ("Carregador Veicular com Cabo USB C", "automotivo", (MULHER, CASA)),
])
def test_categoria_e_grupos_pelo_titulo(title, category, groups):
    assert routing.category_for_title(title, GROUPS) == category
    assert groups_for(category, title) == groups


BABA = "Suporte de Babá Eletrônica Para Berço Universal Ajustável Flexível Monitor Bebê"


@pytest.mark.parametrize(("category", "title", "final"), [
    ("setup", BABA, "maternidade"),
    ("setup", "Suporte Monitor Articulado Para Mesa", "setup"),
    ("pet", "Shampoo Para Cães Antipulgas e Carrapatos", "pet"),
    ("eletronicos", "Fone Bluetooth Infantil", "eletronicos"),
    ("casa", "Air Fryer 4L Mondial", "eletrodomesticos"),
    ("casa", "Organizador de Cozinha para Air Fryer", "casa"),  # keyword inteira das duas: mantém a busca
    ("casa", "Mouse Sem Fio Gamer RGB", "casa"),  # 2 palavras de informatica, mas nenhuma keyword inteira
    ("casa", "Produto Qualquer", "casa"),
    ("casa", "Liquidificador Mondial", "eletrodomesticos"),
    ("desconhecida", BABA, "desconhecida"),
    # Título de bebê ou feminino que já está no grupo desse público: não troca.
    ("maternidade", "Termômetro Digital Infantil Bebê", "maternidade"),
    ("maternidade", "Ventilador para Carrinho de Bebê", "maternidade"),
    ("moda", "Chuteira Infantil Society Menino", "moda"),
    ("moda", "Chuteira Feminina Campo", "moda"),
    ("moda", "Chuteira Society", "esporte"),
    # 2 palavras em comum com a busca vencem uma keyword de uma palavra só ("ventilador").
    ("informatica", "Cooler Ventilador para Processador AM4", "informatica"),
    # O cabo USB C costuma ser só um acessório do produto: sozinho, não troca.
    ("casa", "Luminária de Mesa com Cabo USB C", "casa"),
    ("beleza", "Escova Alisadora sem Fio Cabo USB C", "beleza"),
    ("automotivo", "Mini Compressor de Ar Portátil Cabo USB-C", "automotivo"),
    ("casa", "Fone Bluetooth com Cabo USB C", "eletronicos"),  # a outra keyword ainda troca
    ("eletronicos", "Cabo USB C Turbo 2m", "eletronicos"),
])
def test_reclassifica_pelo_titulo(category, title, final):
    assert routing.reclassify(category, title) == final
    assert routing.reclassify(category, title, GROUPS) == final


def test_reclassifica_so_para_categoria_com_canal():
    assert routing.reclassify("setup", BABA, {TECNOLOGIA}) == "setup"


def test_categoria_pelo_titulo_so_com_grupo_que_tem_canal():
    # "Fita LED RGB Gamer": casa só chega à tecnologia pelo refino; com canal só de tecnologia, vale.
    assert routing.category_for_title("Fita LED RGB Gamer", {TECNOLOGIA}) in {"casa", "setup"}
    # "Organizador de cozinha" só iria para o grupo_casa: sem canal dele, não classifica.
    assert routing.category_for_title("Organizador de cozinha", {TECNOLOGIA, PET}) is None


# --- configuração -----------------------------------------------------------


def test_canais_por_grupo_com_apelido_sem_prefixo():
    s = Settings(_env_file=None, telegram_channels='{"grupo_mulher": "-1", "pet": "-2"}')
    assert s.telegram_channels == {"grupo_mulher": "-1", "grupo_pet": "-2"}


@pytest.mark.parametrize("key", ["eletrodomesticos", "grupo_eletrodomesticos"])
def test_eletrodomesticos_vale_como_grupo_nos_dois_destinos(key):
    s = Settings(_env_file=None, telegram_channels=f'{{"{key}": "-1"}}', whatsapp_groups=f'{{"{key}": "1203@g.us"}}')
    assert s.telegram_channels == {ELETRODOMESTICOS: "-1"}
    assert s.whatsapp_groups == {ELETRODOMESTICOS: "1203@g.us"}
    assert LEGACY_KEYS["TELEGRAM_CHANNELS"] == LEGACY_KEYS["WHATSAPP_GROUPS"] == []


def test_nicho_antigo_e_ignorado_com_registro():
    s = Settings(_env_file=None, telegram_channels='{"beleza": "-1", "grupo_casa": "-2"}')
    assert s.telegram_channels == {"grupo_casa": "-2"}
    assert LEGACY_KEYS["TELEGRAM_CHANNELS"] == ["beleza"]


@pytest.mark.parametrize("raw", ['{"grupo_mulherr": "-1"}', '{"pet": "-1", "grupo_pet": "-2"}'])
def test_chave_invalida_ou_repetida_da_erro(raw):
    with pytest.raises(ValidationError, match="TELEGRAM_CHANNELS"):
        Settings(_env_file=None, telegram_channels=raw)


def test_agente_so_com_nichos_antigos_pede_a_troca(monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {})
    monkeypatch.setitem(LEGACY_KEYS, "TELEGRAM_CHANNELS", ["beleza", "petshop"])
    with pytest.raises(agent_mod.ConfigError, match="nichos antigos"):
        agent_mod.MarketingAgent()


# --- Shopee: AMS e desconto mínimo -----------------------------------------


def _shopee(nodes):
    queries = []

    def handler(request):
        queries.append(json.loads(request.content)["query"])
        return httpx.Response(200, json={"data": {"productOfferV2": {"nodes": nodes}}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ShopeeAdapter(ShopeeService(app_id="app", secret="secret", http_client=http)), queries


def test_shopee_so_ams_sem_categoria_no_graphql(monkeypatch):
    adapter, queries = _shopee([NODE])
    run(adapter.search_offers("ração"))
    assert "isAMSOffer: true" in queries[0]
    assert "productCatId" not in queries[0] and "categoryId" not in queries[0]
    monkeypatch.setattr(settings, "shopee_ams_only", False)
    run(adapter.search_offers("ração"))
    assert "isAMSOffer" not in queries[1]


def test_desconto_minimo_da_shopee(monkeypatch):
    monkeypatch.setattr(settings, "shopee_min_discount_pct", 20)
    offers = [Offer(source="shopee", item_id=str(i), title="x", image=None, link_product=None, price_now=10,
                    discount_pct=d)
              for i, d in ((1, 30), (2, 10), (3, None))]
    assert [o.item_id for o in agent_mod.MarketingAgent._min_discount(offers, "shopee")] == ["1"]
    assert len(agent_mod.MarketingAgent._min_discount(offers, "mercadolivre")) == 3
    monkeypatch.setattr(settings, "shopee_min_discount_pct", 0)
    assert len(agent_mod.MarketingAgent._min_discount(offers, "shopee")) == 3


def test_desconto_minimo_validado():
    with pytest.raises(ValidationError, match="SHOPEE_MIN_DISCOUNT_PCT"):
        Settings(_env_file=None, shopee_min_discount_pct=100)


# --- Mercado Livre: categoria só Full ---------------------------------------


def test_mercado_livre_busca_categoria_so_full():
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        return httpx.Response(200, json={"ofertas": []})

    adapter = MercadoLivreAdapter("http://ml", "x" * 40, transport=httpx.MockTransport(handler))
    assert run(adapter.search_category("MLB1071")) == []
    assert seen == [{"categoria": "MLB1071", "full": "true", "limite": "20"}]


# --- agente: um post por grupo, dedup por grupo ------------------------------


async def _posts():
    async with AsyncSession(agent_mod.engine) as s:
        return (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars().all()


PET_NODE = {**NODE, "productName": "Fonte Bebedouro para Gato 2L"}


@pytest.fixture
def all_groups(monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", dict(ALL))


def _pet_rule(agent, monkeypatch):
    [rule] = [r for r in SEARCH_RULES if r.source == "shopee" and r.query == "fonte para gato"]
    monkeypatch.setattr(agent, "_pick_rule", lambda source: rule, raising=False)


def test_oferta_pet_vira_um_post_em_cada_grupo(fresh_db, all_groups, monkeypatch):
    agent, calls = _make_agent([PET_NODE])
    _pet_rule(agent, monkeypatch)
    assert run(agent.run(now=NOW)) == 1
    posts = run(_posts())
    assert [(p.niche, p.channel_id, p.status) for p in posts] == [
        (PET, ALL[PET], "pending"), (CASA, ALL[CASA], "pending"),
    ]
    # Cada grupo tem o próprio link, com o grupo no sub_id.
    assert [ids[:2] for ids in calls["sub_ids"]] == [["tg", "pet"], ["tg", "casa"]]


def test_ciclo_confere_a_categoria_pelo_titulo(fresh_db, all_groups, monkeypatch, caplog_loguru):
    from models.db import PriceHistory

    agent, _ = _make_agent([{**NODE, "productName": BABA}])
    [rule] = rules("shopee", "suporte monitor")
    monkeypatch.setattr(agent, "_pick_rule", lambda source: rule, raising=False)
    assert run(agent.run(dry_run=True, now=NOW)) == 1
    assert run(_posts()) == []
    assert f"🔀 Categoria pelo título: setup -> maternidade: {BABA}" in caplog_loguru.text
    assert run(agent.run(now=NOW)) == 1
    assert [(p.niche, p.channel_id) for p in run(_posts())] == [(MATERNIDADE_AUTO, ALL[MATERNIDADE_AUTO])]

    async def history():
        async with AsyncSession(agent_mod.engine) as s:
            return (await s.execute(select(PriceHistory))).scalars().all()

    assert [h.niche for h in run(history())] == ["setup"]  # o histórico fica com a categoria da busca


def test_ciclo_do_mercado_livre_confere_a_categoria_pelo_titulo(fresh_db, all_groups, monkeypatch):
    agent, _ = _make_agent([])
    [rule] = rules("mercadolivre", "MLB1574")
    monkeypatch.setattr(agent, "_pick_rule", lambda source: rule, raising=False)

    class ML:
        source = "mercadolivre"

        async def search_category(self, category_id, limit=20):
            return [Offer(source="mercadolivre", item_id="MLB1", title="Air Fryer 4L Mondial",
                          image="https://cdn/img.jpg", link_product="https://www.mercadolivre.com.br/p/MLB1",
                          price_now=200, price_ref=400, discount_pct=100, rating=5, sales=10000)]

        async def make_affiliate_link(self, offer, sub_ids):
            return "https://meli.la/abc123"

    monkeypatch.setattr(settings, "discovery_sources", ["mercadolivre"])
    agent.extra_adapters = {"mercadolivre": ML()}
    assert run(agent.run(now=NOW)) == 1
    assert [p.niche for p in run(_posts())] == [ELETRODOMESTICOS]


def test_grupo_sem_canal_fica_de_fora(fresh_db, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {PET: "-100pet"})
    agent, _ = _make_agent([PET_NODE])
    _pet_rule(agent, monkeypatch)
    run(agent.run(now=NOW))
    assert [p.niche for p in run(_posts())] == [PET]


AIR_FRYER = {**NODE, "productName": "Air Fryer 4L Mondial"}


def test_eletrodomestico_sai_so_no_grupo_novo_com_dedup(fresh_db, all_groups, monkeypatch):
    agent, calls = _make_agent([AIR_FRYER])
    [rule] = rules("shopee", "air fryer")
    monkeypatch.setattr(agent, "_pick_rule", lambda source: rule, raising=False)
    assert run(agent.run(now=NOW)) == 1
    [post] = run(_posts())
    assert (post.niche, post.channel_id) == (ELETRODOMESTICOS, ALL[ELETRODOMESTICOS])
    assert [ids[:2] for ids in calls["sub_ids"]] == [["tg", "eletrodomesticos"]]
    run(_publish(post.id, NOW))
    offer = Offer(source="shopee", item_id="1001", title="Air Fryer 4L Mondial", image=None, link_product=None,
                  price_now=49.9)
    later = NOW + timedelta(hours=1)
    assert "cooldown" in run(agent._check_memory(offer, ELETRODOMESTICOS, later))
    assert run(agent._check_memory(offer, CASA, later)) is None


async def _publish(post_id: int, when: datetime):
    async with AsyncSession(agent_mod.engine) as s:
        post = await s.get(ScheduledPost, post_id)
        post.status = "published"
        await record_sent(s, post, when)
        await s.commit()


def test_dedup_por_grupo(fresh_db, all_groups, monkeypatch):
    agent, _ = _make_agent([PET_NODE])
    _pet_rule(agent, monkeypatch)
    run(agent.run(now=NOW))
    pet_post, casa_post = run(_posts())
    run(_publish(pet_post.id, NOW))
    # O registro é por grupo: o envio no grupo_pet não grava nada para o grupo_casa.
    async def keys():
        async with AsyncSession(agent_mod.engine) as s:
            return [r.item_id for r in (await s.execute(select(SentProduct))).scalars().all()]
    assert run(keys()) == [sent_key("shopee", "1001", PET)]

    offer = Offer(source="shopee", item_id="1001", title="Fonte Bebedouro para Gato 2L", image=None,
                  link_product=None, price_now=49.9)
    later = NOW + timedelta(hours=1)
    assert "cooldown" in run(agent._check_memory(offer, PET, later))
    assert run(agent._check_memory(offer, CASA, later)) == "já há post deste item na fila do grupo"
    run(_publish(casa_post.id, NOW))
    assert "cooldown" in run(agent._check_memory(offer, CASA, later))
    assert run(agent._check_memory(offer, MULHER, later)) is None


def test_registro_antigo_sem_grupo_vale_para_todos(fresh_db, all_groups):
    agent, _ = _make_agent([])

    async def legacy():
        async with AsyncSession(agent_mod.engine) as s:
            s.add(SentProduct(item_id="1001", product_name="x", sent_at=NOW, last_sent_at=NOW, last_sent_price=10))
            await s.commit()

    run(legacy())
    offer = Offer(source="shopee", item_id="1001", title="x", image=None, link_product=None, price_now=10)
    for group in (PET, CASA):
        assert "cooldown" in run(agent._check_memory(offer, group, NOW + timedelta(days=1)))


def test_ciclo_do_mercado_livre_busca_a_categoria(fresh_db, all_groups, monkeypatch):
    agent, _ = _make_agent([])
    searched = []

    class ML:
        source = "mercadolivre"

        async def search_category(self, category_id, limit=20):
            searched.append(category_id)
            return []

    monkeypatch.setattr(settings, "discovery_sources", ["mercadolivre"])
    agent.extra_adapters = {"mercadolivre": ML()}
    for _ in range(30):
        run(agent.run(now=NOW))
    assert searched and set(searched) <= {r.query for r in SEARCH_RULES if r.source == "mercadolivre"}


def test_ciclo_so_escolhe_categorias_cujo_grupo_padrao_tem_canal(monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {MATERNIDADE_AUTO: "-1"})
    agent = agent_mod.MarketingAgent.__new__(agent_mod.MarketingAgent)
    # "automotivo" só chega à maternidade pelo refino: buscar nela desperdiçaria o ciclo.
    for source in ("shopee", "mercadolivre"):
        assert {agent._pick_rule(source).category for _ in range(60)} == {"maternidade", "automotivo_bebe"}


def test_mesmo_canal_em_dois_grupos_recebe_um_post(fresh_db, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {PET: "-100x", CASA: "-100x"})
    agent, _ = _make_agent([PET_NODE])
    _pet_rule(agent, monkeypatch)
    run(agent.run(now=NOW))
    assert [p.niche for p in run(_posts())] == [PET]


def test_post_antigo_do_canal_conta_para_o_grupo(fresh_db, all_groups):
    """Post de antes dos grupos (niche "petshop") no canal que virou o grupo_pet."""
    agent, _ = _make_agent([])

    async def old_post():
        async with AsyncSession(agent_mod.engine) as s:
            s.add(ScheduledPost(product_name="Fonte Bebedouro para Gato 2L", item_id="1001", niche="petshop",
                                channel_id=ALL[PET], status="pending", scheduled_time=NOW, created_at=NOW))
            await s.commit()

    run(old_post())
    offer = Offer(source="shopee", item_id="1001", title="x", image=None, link_product=None, price_now=10)
    assert run(agent._check_memory(offer, PET, NOW)) == "já há post deste item na fila do grupo"
    assert run(agent._check_memory(offer, CASA, NOW)) is None
    assert [t for *_, t in run(agent._recent_titles(PET, NOW))] == ["Fonte Bebedouro para Gato 2L"]


def test_publicacao_de_post_antigo_grava_chave_sem_grupo():
    post = ScheduledPost(product_name="x", item_id="1001", niche="petshop", scheduled_time=NOW, price=10)

    class Session:
        async def execute(self, _):
            class R:
                def scalars(self):
                    class S:
                        def first(self):
                            return None
                    return S()
            return R()

        def add(self, row):
            self.row = row

    session = Session()
    run(record_sent(session, post, NOW))
    assert session.row.item_id == "1001"  # bloqueia todos os grupos, como os registros antigos


def test_desconto_minimo_depois_do_historico(fresh_db, all_groups, monkeypatch):
    from models.db import PriceHistory

    monkeypatch.setattr(settings, "shopee_min_discount_pct", 50)
    agent, _ = _make_agent([{**PET_NODE, "priceDiscountRate": 10}])
    _pet_rule(agent, monkeypatch)
    assert run(agent.run(now=NOW)) == 0

    async def history():
        async with AsyncSession(agent_mod.engine) as s:
            return (await s.execute(select(PriceHistory))).scalars().all()

    assert len(run(history())) == 1  # o histórico grava antes do filtro


# --- /ml: grupo ou categoria -------------------------------------------------

ML_ARGS = "| Fonte para Gato | 99,90 | https://meli.la/abc123 | https://http2.mlstatic.com/x.jpg"


def test_ml_aceita_grupo_ou_categoria(all_groups):
    assert parse_ml_command("grupo_pet " + ML_ARGS).niche == "grupo_pet"
    assert parse_ml_command("pet " + ML_ARGS).niche == "pet"
    with pytest.raises(ManualEntryError, match="desconhecido"):
        parse_ml_command("beleza_x " + ML_ARGS)


@pytest.mark.parametrize("key", ["eletrodomesticos", "grupo_eletrodomesticos"])
def test_ml_eletrodomesticos_vai_so_para_o_grupo_novo(fresh_db, all_groups, key):
    agent, _ = _make_agent([])

    class ML:
        source = "mercadolivre"

        async def make_affiliate_link(self, offer, sub_ids):
            return offer.link_product

    agent.extra_adapters = {"mercadolivre": ML()}
    run(agent.add_manual_offer(parse_ml_command(f"{key} {ML_ARGS}"), now=NOW))
    assert [p.niche for p in run(_posts())] == [ELETRODOMESTICOS]


def test_cupom_de_eletrodomesticos_chega_ao_grupo_novo(all_groups):
    assert groups_for(niche_from_category("Eletrodomésticos"), "Air Fryer 4L Mondial") == (ELETRODOMESTICOS,)


def test_ml_grupo_sem_canal(monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {PET: "-1"})
    with pytest.raises(ManualEntryError, match="não tem canal"):
        parse_ml_command("grupo_casa " + ML_ARGS)
    with pytest.raises(ManualEntryError, match="não tem grupo de destino"):
        parse_ml_command("informatica " + ML_ARGS)


def test_ml_por_categoria_vai_para_os_grupos_dela(fresh_db, all_groups):
    agent, _ = _make_agent([])
    agent.extra_adapters = {}

    class ML:
        source = "mercadolivre"

        async def make_affiliate_link(self, offer, sub_ids):
            return offer.link_product

    agent.extra_adapters = {"mercadolivre": ML()}
    reply = run(agent.add_manual_offer(parse_ml_command("pet " + ML_ARGS), now=NOW))
    assert "grupo_pet: post #" in reply and "grupo_casa: post #" in reply
    assert [p.niche for p in run(_posts())] == [PET, CASA]
    reply = run(agent.add_manual_offer(parse_ml_command("grupo_pet " + ML_ARGS), now=NOW))
    assert "grupo_pet: não agendei" in reply


def test_mesmo_grupo_do_whatsapp_recebe_a_oferta_uma_vez(fresh_db, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", {PET: "-100pet", CASA: "-100casa"})
    monkeypatch.setattr(settings, "whatsapp_mode", "waha")
    monkeypatch.setattr(settings, "whatsapp_groups", {PET: "1203@g.us", CASA: "1203@g.us"})
    agent, _ = _make_agent([PET_NODE])
    _pet_rule(agent, monkeypatch)
    run(agent.run(now=NOW))
    posts = run(_posts())
    assert sorted((p.destination, p.niche) for p in posts) == [
        ("telegram", CASA), ("telegram", PET), ("whatsapp", PET),
    ]


def test_titulo_do_lote_usa_o_nome_do_grupo():
    from services.sinks.whatsapp_queue import digest_title

    assert {g: routing.group_label(g) for g in GROUPS} == {
        MULHER: "Promo Delas",
        HOMEM: "Promo Deles",
        CASA: "Promo da Casa",
        PET: "Promo dos Pets",
        ELETRODOMESTICOS: "Promo dos Eletrodomésticos",
        TECNOLOGIA: "Achadinhos do Mundo Tec",
        MATERNIDADE_AUTO: "Promo dos Babys",
    }
    assert "Promo dos Babys" in digest_title(MATERNIDADE_AUTO, NOW)
    assert "Pet" in digest_title("pet", NOW)  # lote antigo, de antes dos grupos


@pytest.mark.parametrize(("category", "query", "groups"), [
    ("beleza", "shampoo", (MULHER,)),
    ("beleza", "kit cronograma capilar", (MULHER,)),
    ("automotivo", "câmera de ré", (MULHER, CASA)),
    ("automotivo", "som automotivo bluetooth", (MULHER, CASA)),
    ("pet", "shampoo para cachorro", (PET, CASA)),
])
def test_keywords_novas_da_shopee(category, query, groups):
    [rule] = rules("shopee", query)
    assert (rule.category, rule.target_groups) == (category, groups)


@pytest.mark.parametrize(("category", "title", "final", "groups"), [
    ("pet", "Shampoo para Cachorro Pelos Claros", "pet", (PET, CASA)),  # não vai à beleza
    ("casa", "Kit Cronograma Capilar Completo", "beleza", (MULHER,)),
    ("casa", "Câmera de Ré Automotiva com Sensor", "automotivo", (MULHER, CASA)),
    ("beleza", "Shampoo Masculino Anticaspa", "beleza", (HOMEM,)),  # o refino masculino continua
    ("automotivo", "Capa de Banco Carro Infantil", "automotivo", (MATERNIDADE_AUTO,)),
])
def test_keywords_novas_no_titulo(category, title, final, groups):
    assert routing.reclassify(category, title, GROUPS) == final
    assert groups_for(final, title) == groups


@pytest.mark.parametrize(("category", "title"), [
    ("pet", "Shampoo Para Cães e Gatos Pelos Claros 500ml"),
    ("pet", "Shampoo Pet Clean Neutro 700ml"),
    ("pet", "Shampoo Sanol Dog Neutro 500ml"),
    ("pet", "Shampoo e Condicionador Pet Society Cães"),
    ("pet", "Condicionador Para Cachorro Pelos Longos"),
    ("pet", "Capa de Banco Carro Pet Impermeável Cachorro"),
    ("automotivo", "Shampoo Automotivo Concentrado Vonixx"),
    ("automotivo", "Condicionador de Plásticos Automotivo"),
    ("casa", "Condicionador de Tecidos Amaciante"),
])
def test_shampoo_e_condicionador_nao_levam_outra_busca_a_beleza(category, title):
    assert routing.reclassify(category, title, GROUPS) == category


@pytest.mark.parametrize(("title", "category"), [
    ("Shampoo Para Cães Pelos Brancos 500ml", "pet"),
    ("Shampoo Para Gatos Neutro", "pet"),
    ("Shampoo Automotivo Lava Auto 1,5L", "automotivo"),
    ("Shampoo Elseve Hidra Hialurônico 400ml", "beleza"),
])
def test_shampoo_pelo_titulo(title, category):
    assert routing.category_for_title(title, GROUPS) == category


# --- buscas próprias dos grupos (GROUP_SEARCHES) ---

def test_todo_grupo_tem_buscas_proprias_com_categoria_que_leva_a_ele():
    assert set(routing.GROUP_SEARCHES) == set(GROUPS) == set(routing.GROUP_MAIN_CATEGORY)
    for group, rules in routing.GROUP_SEARCH_RULES.items():
        assert [r.query for r in rules if r.source == "shopee"] == list(routing.GROUP_SEARCHES[group]["shopee"])
        for rule in rules:
            assert rule.group == group and group in CATEGORIES[rule.category].groups, rule


@pytest.mark.parametrize(("group", "query", "category"), [
    (MULHER, "secador de cabelo", "beleza"),       # a mesma busca da categoria
    (TECNOLOGIA, "ssd", "informatica"),            # contida em "ssd nvme"
    (MULHER, "legging", "moda"),                   # refino da moda pelo título ("legging*")
    (HOMEM, "chuteira", "esporte"),
    (MATERNIDADE_AUTO, "fralda", "maternidade"),   # em nenhuma categoria: a principal do grupo
    (MATERNIDADE_AUTO, "bebê conforto", "automotivo_bebe"),
    (CASA, "toalha de banho", "casa"),
    (ELETRODOMESTICOS, "sanduicheira", "eletrodomesticos"),
])
def test_categoria_base_das_buscas_do_grupo(group, query, category):
    [rule] = [r for r in routing.GROUP_SEARCH_RULES[group] if r.query == query]
    assert rule.category == category


_TODOS = dict.fromkeys(GROUPS, "-1")


@pytest.mark.parametrize(("group", "category", "title", "final"), [
    # Título claramente de pet na busca do Babys: vai para o pet.
    (MATERNIDADE_AUTO, "maternidade", "Fralda Descartável Higiênica para Cães Machos Tamanho M", "pet"),
    (CASA, "casa", "Cama para Cachorro Grande Lavável", "pet"),
    (MATERNIDADE_AUTO, "maternidade", "Mamadeira para Filhotes de Cachorro e Gato", "pet"),
    (MATERNIDADE_AUTO, "maternidade", "Lenço Umedecido para Pets 100un", "pet"),
    # Título de bebê na busca de outro grupo: vai para a maternidade.
    (PET, "pet", "Banheira Bebê Dobrável com Termômetro", "maternidade"),
    (CASA, "casa", "Tapete Infantil Bebê Cachorrinho", "maternidade"),
    # Também do público do grupo da busca, ou dos dois públicos: fica.
    (MATERNIDADE_AUTO, "maternidade", "Mamadeira Bebê Estampa Gatinho 240ml", "maternidade"),
    (MATERNIDADE_AUTO, "maternidade", "Fralda Pampers Confort Sec Tamanho G 60 Unidades", "maternidade"),
    (CASA, "casa", "Banheira Dobrável para Bebês e para Cães", "casa"),
    # Estampa e formato de bicho, "cachorro quente", "pet", "dog" e "gato*" sozinhos não decidem.
    (TECNOLOGIA, "eletronicos", "Headset Gamer Orelha de Gato RGB", "eletronicos"),
    (TECNOLOGIA, "eletronicos", "Fone Bluetooth Orelha de Gatinho LED", "eletronicos"),
    (ELETRODOMESTICOS, "eletrodomesticos", "Máquina de Cachorro Quente Elétrica", "eletrodomesticos"),
    (ELETRODOMESTICOS, "eletrodomesticos", "Forma para Cachorro Quente Antiaderente", "eletrodomesticos"),
    (MULHER, "moda", "Bolsa Feminina Transversal Gatinho", "moda"),
    (MULHER, "beleza", "Kit Maquiagem Infantil Gatinho", "beleza"),
    (MATERNIDADE_AUTO, "maternidade", "Mamadeira Anticólica Gatinho 260ml", "maternidade"),
    (CASA, "casa", "Luminária LED Gatinho", "casa"),
    (CASA, "casa", "Jogo de Cama Estampa Cachorro", "casa"),
    (MULHER, "beleza", "Garrafa Pet Squeeze 2L", "beleza"),
    (ELETRODOMESTICOS, "eletrodomesticos", "Máquina de Hot Dog Elétrica", "eletrodomesticos"),
    (HOMEM, "fitness", "Garrafa Gatorade 1L Academia", "fitness"),
    # O reclassify continua valendo: keyword inteira de outra categoria.
    (MATERNIDADE_AUTO, "maternidade", "Tapete Higiênico Descartável 30 Unidades", "pet"),
])
def test_categoria_da_oferta_da_busca_do_grupo(group, category, title, final):
    assert routing.group_search_category(group, category, title, _TODOS) == final


@pytest.mark.parametrize(("channels", "groups"), [
    ({MATERNIDADE_AUTO: "-1"}, set()),               # sem canal do pet nem da casa: fica de fora
    ({MATERNIDADE_AUTO: "-1", CASA: "-2"}, {CASA}),  # o pet também vai ao grupo_casa
])
def test_publico_sem_canal_segue_o_roteamento_normal(channels, groups):
    title = "Fralda Descartável Higiênica para Cães Machos Tamanho M"
    category = routing.group_search_category(MATERNIDADE_AUTO, "maternidade", title, channels)
    assert category == "pet" and set(groups_for(category, title)) & set(channels) == groups
