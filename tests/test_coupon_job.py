"""Posts com cupom do canal oficial do ML: cálculo, legenda, CouponJob e expiração. Sem rede."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.routing import CATEGORIES, GROUPS
from config.settings import engine, settings
from core.coupon_job import CouponJob, niche_from_category
from core.scheduler import SchedulerService
from models.db import MlCoupon, NicheCache, ScheduledPost
from models.offer import Offer
from services.caption import build_offer_caption
from services.marketplaces.mercadolivre import MercadoLivreAdapter
from services.ml_coupons import estimated_price
from tests.test_agent_dry_run import NODE, FakeTelegram, _make_agent

# 20/12/2026 12:00 em São Paulo (dentro da janela de postagem).
NOW = datetime(2026, 12, 20, 15, 0, tzinfo=UTC)
END_OF_DAY = datetime(2026, 12, 21, 2, 59, 59, tzinfo=UTC)  # 23:59:59 de 20/12 em SP
TOKEN = "x" * 40  # baixa entropia de propósito (gitleaks)


def run(coro):
    return asyncio.run(coro)


class _RelogioParado(datetime):
    """Relógio parado em NOW para o código que lê a hora real.

    O agente monta a legenda sem passar ``now``, e ela confere a validade do cupom
    pelo relógio real: sem isso, o cupom que vale até END_OF_DAY venceria quando os
    testes rodassem depois de 20/12/2026.
    """

    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)


@pytest.fixture(autouse=True)
def relogio_parado(monkeypatch):
    import services.caption
    import services.whatsapp_format

    for module in (services.caption, services.whatsapp_format):
        monkeypatch.setattr(module, "datetime", _RelogioParado)


class _LlmFake:
    """Finge o ``client.chat.completions.create`` do agente (mesmo LLM do copy)."""

    def __init__(self, content: str | None = None, exc: Exception | None = None) -> None:
        self.content = content
        self.exc = exc
        self.chamadas = 0
        self.ultimo_prompt = ""

    async def create(self, **kwargs) -> object:
        self.chamadas += 1
        mensagens = kwargs.get("messages") or []
        self.ultimo_prompt = mensagens[-1].get("content", "") if mensagens else ""
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def _instalar_llm_fake(agent, fake: _LlmFake, monkeypatch) -> None:
    cliente_falso = type(
        "Cliente", (), {"chat": type("Chat", (), {"completions": fake})()}
    )()
    monkeypatch.setattr(agent.caption, "client", cliente_falso, raising=False)


class _LlmSequencia:
    """Responde uma coisa por chamada (exceção ou conteúdo), para testar retomada."""

    def __init__(self, respostas: list) -> None:
        self.respostas = respostas
        self.chamadas = 0
        self.ultimo_prompt = ""

    async def create(self, **kwargs) -> object:
        resposta = self.respostas[min(self.chamadas, len(self.respostas) - 1)]
        self.chamadas += 1
        mensagens = kwargs.get("messages") or []
        self.ultimo_prompt = mensagens[-1].get("content", "") if mensagens else ""
        if isinstance(resposta, Exception):
            raise resposta
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=resposta))])


async def niche_cache_items() -> set[str]:
    async with AsyncSession(engine) as session:
        rows = (await session.execute(select(NicheCache))).scalars().all()
        return {r.item_id for r in rows}


# --- cálculo ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("price", "kind", "value", "cap", "expected"),
    [
        (203.40, "pct", 30, None, "142.38"),  # % sem teto
        (203.40, "pct", 30, 500, "142.38"),  # teto não atingido
        (2000, "pct", 30, 500, "1500.00"),  # teto atingido: 600 -> 500
        (2299, "fixed", 250, None, "2049.00"),
        (199.90, "fixed", 250, None, "0.00"),  # nunca negativo
        (0.05, "pct", 50, None, "0.02"),  # 0.025 -> ROUND_HALF_EVEN
        (0.15, "pct", 50, None, "0.08"),  # 0.075 -> ROUND_HALF_EVEN
    ],
)
def test_estimated_price(price, kind, value, cap, expected):
    assert estimated_price(price, kind, value, cap) == Decimal(expected)


def test_estimated_price_tipo_invalido():
    with pytest.raises(ValueError):
        estimated_price(10, "bogus", 1, None)


def test_offer_recusa_tipo_de_cupom_invalido():
    with pytest.raises(ValueError):
        Offer(source="mercadolivre", item_id="1", title="x", image=None, link_product=None,
              price_now=1.0, coupon_kind="bogus")


# --- legenda ----------------------------------------------------------------


def ml_offer(**changes) -> Offer:
    values = dict(
        source="mercadolivre", item_id="MLB1", title="Panela de Pressão", image="https://http2.mlstatic.com/i.jpg",
        link_product="https://www.mercadolivre.com.br/p/MLB1", price_now=203.40,
    )
    values.update(changes)
    return Offer(**values)


def with_ml_coupon(offer: Offer, **changes) -> Offer:
    from dataclasses import replace

    values = dict(coupon_code="PEGAESSA30", coupon_valid_until=datetime(2026, 12, 24, 2, 59, 59, tzinfo=UTC),
                  coupon_kind="pct", coupon_value=30.0, coupon_max_discount=500.0, coupon_min_value=1.0)
    values.update(changes)
    return replace(offer, **values)


def test_legenda_com_cupom_do_ml():
    caption = build_offer_caption(with_ml_coupon(ml_offer()), "", "https://meli.la/abc", now=NOW)
    assert caption == (
        "<b>Panela de Pressão</b>\n"
        "\n"
        "💰 R$ 203,40\n"
        "🎟 Com o cupom <code>PEGAESSA30</code>: ~R$ 142,38 (30% OFF, máx. R$ 500)\n"
        "⏳ Válido até 23/12, enquanto durarem os estoques\n"
        "\n"
        "👉 https://meli.la/abc"
    )


def test_legenda_cupom_fixo_sem_teto_valido_so_hoje():
    offer = with_ml_coupon(ml_offer(price_now=2299.0), coupon_code="TECHMELI", coupon_kind="fixed",
                           coupon_value=250.0, coupon_max_discount=None, coupon_valid_until=END_OF_DAY)
    caption = build_offer_caption(offer, "", "https://meli.la/abc", now=NOW)
    assert "🎟 Com o cupom <code>TECHMELI</code>: ~R$ 2.049,00 (R$ 250 OFF)" in caption
    assert "⏳ Válido só hoje, enquanto durarem os estoques" in caption


def test_legenda_com_cupom_nunca_vira_de_por():
    caption = build_offer_caption(with_ml_coupon(ml_offer(price_ref=300.0, price_ref_type="was")), "", "l", now=NOW)
    assert "<s>" not in caption and "→" not in caption
    assert "~R$" in caption


def test_legenda_com_cupom_vencido_nao_e_montada():
    from services.caption import ExpiredCouponError

    offer = with_ml_coupon(ml_offer(), coupon_valid_until=NOW - timedelta(seconds=1))
    with pytest.raises(ExpiredCouponError):
        build_offer_caption(offer, "", "l", now=NOW)


def test_legendas_antigas_nao_mudam():
    # Sem cupom.
    assert build_offer_caption(ml_offer(), "", "https://meli.la/abc", now=NOW) == (
        "<b>Panela de Pressão</b>\n\n💰 R$ 203,40\n\n👉 https://meli.la/abc"
    )
    # Cupom do admin (tabela coupon, sem tipo/valor): o bloco antigo, sem preço estimado.
    admin = ml_offer(coupon_code="ADMIN10", coupon_min_value=100.0,
                     coupon_valid_until=datetime(2026, 12, 24, 2, 59, 59, tzinfo=UTC))
    caption = build_offer_caption(admin, "", "https://meli.la/abc", now=NOW)
    assert "🎟️ Cupom: <code>ADMIN10</code> (compras a partir de R$ 100,00)" in caption
    assert "⏳ Cupom válido até 23/12 às 23:59" in caption
    assert "~" not in caption


# --- categoria -> nicho -----------------------------------------------------


ALL_CHANNELS = {group: f"-100{group}" for group in GROUPS}


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        # Categorias que aparecem no canal com nicho próprio.
        ("Beleza", "beleza"),
        ("Moda", "moda"),
        ("Saúde", "saude"),
        ("Acessórios para veículos", "automotivo"),
        ("Eletrodoméstico", "eletrodomesticos"),
        ("Eletrodomésticos", "eletrodomesticos"),
        ("Pet Shop", "pet"),
        # Amplas demais: o agente decide pelo título do produto.
        ("Tecnologia", None),
        ("Tech", None),
        ("Eletrônicos e Tecnologia", None),
        ("Indústria e comércio", None),
        ("Casa & Decor", None),
        ("Móveis", None),
        ("Brinquedos e Bebês", None),
        ("Livros", None),
        (None, None),
    ],
)
def test_niche_from_category(category, expected, monkeypatch):
    monkeypatch.setattr(settings, "telegram_channels", ALL_CHANNELS)
    assert niche_from_category(category) == expected


def test_categoria_com_nicho_sem_canal_nao_vale():
    assert niche_from_category("Beleza") is None  # o ambiente de teste só tem tecnologia e pet


# --- CouponJob --------------------------------------------------------------


def ml_item(item_id, title, price, **changes):
    item = {
        "item_id": item_id, "titulo": title, "url": f"https://www.mercadolivre.com.br/p/{item_id}",
        "preco": price, "preco_anterior": None, "desconto": 30, "nota": 4.9, "vendas": 5000,
        "imagem": "https://http2.mlstatic.com/i.jpg", "patrocinado": False,
    }
    item.update(changes)
    return item


class MlService:
    """ml_service falso: GET /lista e POST /link."""

    def __init__(self, items, lista_status=200, lista_erro="sessao_expirada", link_status=200):
        self.items = items
        self.lista_status = lista_status
        self.lista_erro = lista_erro
        self.link_status = link_status
        self.calls: list[tuple[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.url.path, request.url.params.get("url", "")))
        if request.url.path == "/lista":
            if self.lista_status != 200:
                return httpx.Response(self.lista_status, json={"erro": self.lista_erro})
            return httpx.Response(200, json={"url_final": "https://lista.mercadolivre.com.br/x", "ofertas": self.items})
        if request.url.path == "/link" and self.link_status != 200:
            return httpx.Response(self.link_status, json={"erro": "cdp_indisponivel"})
        if request.url.path == "/link":
            item_id = json.loads(request.content)["url"].rsplit("/", 1)[-1]
            return httpx.Response(200, json={"link": f"https://meli.la/{item_id}"})
        return httpx.Response(404, json={"erro": "x"})


@pytest.fixture
def coupons_on(monkeypatch):
    for name, value in {"coupons_enabled": True, "coupon_max_posts_per_coupon": 2,
                        "coupon_require_approval": True, "min_score": 75, "ml_min_score": None}.items():
        monkeypatch.setattr(settings, name, value)


def make_agent(service: MlService):
    agent, _ = _make_agent([NODE])
    agent.extra_adapters = {
        "mercadolivre": MercadoLivreAdapter("http://ml:8090", TOKEN, transport=httpx.MockTransport(service)),
    }
    return agent


async def add_coupon(**changes) -> int:
    values = dict(code="TECHMELI", kind="fixed", value=250.0, min_purchase=1000.0, max_discount=None,
                  category="Tecnologia", valid_until=END_OF_DAY, scope="categoria",
                  link="https://bit.ly/4kOsYmy", source_msg_id=1, status="ativo")
    values.update(changes)
    async with AsyncSession(engine) as session:
        row = MlCoupon(**values)
        session.add(row)
        await session.commit()
        await session.refresh(row)
        return int(row.id)


async def posts():
    async with AsyncSession(engine) as session:
        return (await session.execute(
            select(ScheduledPost).where(ScheduledPost.destination == "telegram").order_by(ScheduledPost.id)
        )).scalars().all()


async def coupon(coupon_id):
    async with AsyncSession(engine) as session:
        return await session.get(MlCoupon, coupon_id)


# Preço anterior de R$2.000: com R$250 OFF, desconto efetivo de 52,5% (MLB1003),
# 37,5% (MLB1001) e 22,5% (MLB1002), todos acima do mínimo de 20%.
ITEMS = [
    ml_item("MLB1001", "Fone Bluetooth Pro Max", 1500.0, preco_anterior=2000.0),
    ml_item("MLB1002", "Smartwatch Esportivo Titanium", 1800.0, preco_anterior=2000.0),
    ml_item("MLB1003", "Mouse sem fio Gamer RGB", 1200.0, preco_anterior=2000.0),
    ml_item("MLB1004", "Carregador portátil 20000mAh", 400.0),  # abaixo da compra mínima
]


def test_fluxo_inteiro_cria_posts_com_cupom_para_aprovacao(fresh_db, coupons_on):
    service = MlService(ITEMS)
    agent = make_agent(service)
    coupon_id = run(add_coupon())

    assert run(CouponJob(agent).run(now=NOW)) == 2  # COUPON_MAX_POSTS_PER_COUPON

    created = run(posts())
    assert len(created) == 2
    assert {p.status for p in created} == {"awaiting_approval"}
    assert {p.coupon_code for p in created} == {"TECHMELI"}
    assert {p.niche for p in created} == {"grupo_tecnologia"}
    assert [p.item_id for p in created] == ["MLB1003", "MLB1001"]  # maior desconto efetivo primeiro
    assert all("~R$" in p.caption and "(R$ 250 OFF)" in p.caption for p in created)
    assert "MLB1004" not in {p.item_id for p in created}  # compra mínima não atingida
    assert ("/lista", "https://bit.ly/4kOsYmy") in service.calls
    assert run(coupon(coupon_id)).posts_checked_at is not None

    # Cupom já processado: não gera de novo.
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert len(run(posts())) == 2


def test_compra_minima_nao_atingida_por_nenhum(fresh_db, coupons_on):
    agent = make_agent(MlService(ITEMS))
    run(add_coupon(min_purchase=5000.0))
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert run(posts()) == []


def test_sem_aprovacao_vai_direto_para_a_fila(fresh_db, coupons_on, monkeypatch):
    monkeypatch.setattr(settings, "coupon_require_approval", False)
    monkeypatch.setattr(settings, "coupon_max_posts_per_coupon", 1)
    agent = make_agent(MlService(ITEMS))
    run(add_coupon())
    assert run(CouponJob(agent).run(now=NOW)) == 1
    assert [p.status for p in run(posts())] == ["pending"]


def test_categoria_do_cupom_so_é_dica_nao_classifica(fresh_db, coupons_on, monkeypatch):
    # Sem keyword de nicho no título: a categoria "Pet Shop" não classifica por si só.
    fake = _LlmFake(content='{"1": "nenhum"}')
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert fake.chamadas == 1


def test_llm_classifica_nicho_quando_titulo_nao_atinge(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(content='{"1": "pet"}')
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 1
    assert run(posts())[0].niche == "grupo_pet"  # categoria pet → grupo_pet (o grupo_casa não tem canal)
    assert "Pet Shop" in fake.ultimo_prompt  # categoria viaja só como dica
    assert "Kit Organizador Multiuso Alfa" in fake.ultimo_prompt


def test_llm_nicho_fora_da_lista_vira_nenhum(fresh_db, coupons_on, monkeypatch):
    # "beleza" não tem canal configurado no ambiente de teste.
    fake = _LlmFake(content='{"1": "beleza"}')
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 0


def test_llm_json_quebrado_nao_derruba_cupom(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(content="não é JSON, de jeito nenhum")
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 0


def test_llm_timeout_nao_derruba_cupom(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(exc=TimeoutError("o LLM demorou"))
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert fake.chamadas == 1


def test_timeout_na_primeira_rodada_pergunta_de_novo_e_cria_post(fresh_db, coupons_on, monkeypatch):
    fake = _LlmSequencia([TimeoutError("o LLM demorou"), '{"1": "pet"}'])
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    job = CouponJob(agent)
    run(add_coupon(category="Pet Shop"))

    assert run(job.run(now=NOW)) == 0
    assert fake.chamadas == 1
    assert run(niche_cache_items()) == set()  # falha de LLM não foi para o cache

    # Nada em cache e cupom ainda pendente: a segunda rodada chama o LLM de novo e cria o post.
    assert run(job.run(now=NOW + timedelta(minutes=11))) == 1
    assert fake.chamadas == 2
    assert [p.niche for p in run(posts())] == ["grupo_pet"]


def test_llm_lento_estoura_o_tempo_e_fica_fora_do_cache(fresh_db, coupons_on, monkeypatch, caplog_loguru):
    import core.coupon_job as coupon_job

    assert coupon_job.LLM_TIMEOUT_S == 45
    monkeypatch.setattr(coupon_job, "LLM_TIMEOUT_S", 0.05)

    class _LlmLento(_LlmFake):
        cancelado = False

        async def create(self, **kwargs) -> object:
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                self.cancelado = True
                raise
            return await super().create(**kwargs)

    fake = _LlmLento(content='{"1": "pet"}')  # resposta válida, mas tarde demais
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert fake.cancelado
    assert run(niche_cache_items()) == set()
    assert "falha ao classificar nichos pelo LLM (TimeoutError)" in caplog_loguru.text


@pytest.mark.parametrize(
    ("canais", "esperado"),
    [
        (["grupo_casa"], {"1": "automotivo", "2": "casa", "3": "nenhum"}),
        (["grupo_pet"], {"1": "pet", "2": "nenhum"}),
    ],
)
def test_exemplo_do_prompt_so_cita_nichos_validos(monkeypatch, canais, esperado):
    monkeypatch.setattr(settings, "telegram_channels", {c: "-100" for c in canais})
    prompt = CouponJob(SimpleNamespace())._prompt_nicho([ml_offer()], "Pet Shop")
    exemplo = json.loads(prompt[prompt.index("{"):prompt.index("}") + 1])
    assert exemplo == esperado
    assert set(exemplo.values()) <= {*CATEGORIES, "nenhum"}


def test_llm_com_cerca_markdown_e_aceito(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(content='```json\n{"1": "pet"}\n```')
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 1
    assert [p.niche for p in run(posts())] == ["grupo_pet"]


def test_llm_nicho_com_maiuscula_normaliza(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(content='{"1": "Pet"}')
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 1
    assert [p.niche for p in run(posts())] == ["grupo_pet"]


def test_llm_json_parcial_so_cacheia_os_validos(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(content='{"1": "pet", "2": "beleza"}')  # "beleza" não tem canal; o 3 falta
    items = [
        ml_item("MLB8001", "Kit Organizador Um", 1500.0, preco_anterior=2000.0),
        ml_item("MLB8002", "Kit Organizador Dois", 1500.0, preco_anterior=2000.0),
        ml_item("MLB8003", "Kit Organizador Três", 1500.0, preco_anterior=2000.0),
    ]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 1
    assert run(niche_cache_items()) == {"MLB8001"}  # só o válido entrou no cache


def test_llm_falho_nao_grava_nada_no_cache(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(exc=TimeoutError("o LLM demorou"))
    items = [ml_item("MLB9001", "Kit Organizador Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert run(niche_cache_items()) == set()


def test_llm_json_quebrado_nao_grava_nada_no_cache(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(content="não é JSON, de jeito nenhum")
    items = [ml_item("MLB9002", "Kit Organizador Beta", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Pet Shop"))
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert run(niche_cache_items()) == set()


def test_cache_evita_segunda_chamada_do_llm(fresh_db, coupons_on, monkeypatch):
    fake = _LlmFake(content='{"1": "pet"}')
    items = [ml_item("MLB6001", "Kit Organizador Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    job = CouponJob(agent)
    coupon_id = run(add_coupon(category="Pet Shop"))
    assert run(job.run(now=NOW)) == 1
    assert fake.chamadas == 1

    async def liberar_cupom():
        async with AsyncSession(engine) as session:
            row = await session.get(MlCoupon, coupon_id)
            row.posts_checked_at = None
            await session.commit()
    run(liberar_cupom())

    # Mesmo item: já há post na fila (memória/cooldown), então 0 posts novos,
    # e o LLM não é chamado de novo (veio do cache de nicho).
    assert run(job.run(now=NOW + timedelta(minutes=1))) == 0
    assert fake.chamadas == 1


def test_categoria_ampla_nao_é_fallback(fresh_db, coupons_on, monkeypatch):
    # "Tecnologia" é ampla: não vira nicho sem o LLM classificar.
    fake = _LlmFake(content='{"1": "nenhum"}')
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    _instalar_llm_fake(agent, fake, monkeypatch)
    run(add_coupon(category="Tecnologia"))
    assert run(CouponJob(agent).run(now=NOW)) == 0


def test_sem_nicho_nenhum_pula(fresh_db, coupons_on):
    items = [ml_item("MLB2001", "Kit Organizador Multiuso Alfa", 1500.0, preco_anterior=2000.0)]
    agent = make_agent(MlService(items))
    coupon_id = run(add_coupon(category=None))
    # Sem categoria e sem LLM válido: não cria post e fica pendente para tentar de novo
    # (não marca como verificado nem grava "nenhum" no cache).
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert run(coupon(coupon_id)).posts_checked_at is None
    assert run(niche_cache_items()) == set()


def test_falha_do_servico_deixa_o_cupom_para_depois(fresh_db, coupons_on):
    agent = make_agent(MlService(ITEMS, lista_status=503))
    coupon_id = run(add_coupon())
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert run(coupon(coupon_id)).posts_checked_at is None


def test_falha_transitoria_tenta_de_novo_depois_do_intervalo_sem_cupom_novo(fresh_db, coupons_on):
    service = MlService(ITEMS, lista_status=503)
    job = CouponJob(make_agent(service))
    coupon_id = run(add_coupon())

    assert run(job.run(now=NOW)) == 0
    assert run(job.run(now=NOW + timedelta(minutes=5))) == 0  # dentro do intervalo: nem chama
    assert len([c for c in service.calls if c[0] == "/lista"]) == 1

    service.lista_status = 200  # serviço voltou
    assert run(job.run(now=NOW + timedelta(minutes=11))) == 2
    assert run(coupon(coupon_id)).posts_checked_at is not None


def test_link_recusado_pelo_servico_e_falha_permanente(fresh_db, coupons_on):
    service = MlService(ITEMS, lista_status=400, lista_erro="url_invalida")
    job = CouponJob(make_agent(service))
    coupon_id = run(add_coupon())
    assert run(job.run(now=NOW)) == 0
    assert run(coupon(coupon_id)).posts_checked_at is not None  # não insiste até vencer


def test_todas_as_ofertas_falharam_no_link_fica_para_depois(fresh_db, coupons_on):
    service = MlService(ITEMS, link_status=503)
    job = CouponJob(make_agent(service))
    coupon_id = run(add_coupon())
    assert run(job.run(now=NOW)) == 0
    assert run(coupon(coupon_id)).posts_checked_at is None

    service.link_status = 200
    assert run(job.run(now=NOW + timedelta(minutes=11))) == 2
    assert run(coupon(coupon_id)).posts_checked_at is not None


def test_cupom_vencido_ou_sem_link_nao_e_processado(fresh_db, coupons_on):
    service = MlService(ITEMS)
    agent = make_agent(service)
    run(add_coupon(code="SEMLINK", link=None))
    run(add_coupon(code="VENCIDO", status="vencido"))
    assert run(CouponJob(agent).run(now=NOW)) == 0
    assert service.calls == []


def test_desligado_nao_faz_nada(fresh_db, coupons_on, monkeypatch):
    monkeypatch.setattr(settings, "coupons_enabled", False)
    service = MlService(ITEMS)
    run(add_coupon())
    assert run(CouponJob(make_agent(service)).run(now=NOW)) == 0
    assert service.calls == []


def test_sem_ml_service_nao_faz_nada(fresh_db, coupons_on):
    agent, _ = _make_agent([NODE])
    run(add_coupon())
    assert run(CouponJob(agent).run(now=NOW)) == 0


def test_cupom_do_admin_nao_substitui_o_do_ml(fresh_db, coupons_on):
    from services.coupons import add_coupon as add_admin_coupon

    run(add_admin_coupon("ADMIN10", NOW + timedelta(days=3), source="mercadolivre", now=NOW))
    agent = make_agent(MlService(ITEMS[:1]))
    run(add_coupon())
    run(CouponJob(agent).run(now=NOW))
    assert [p.coupon_code for p in run(posts())] == ["TECHMELI"]


def test_post_com_cupom_vencido_no_meio_da_fila_nao_e_publicado(fresh_db, coupons_on, monkeypatch):
    monkeypatch.setattr(settings, "coupon_require_approval", False)
    monkeypatch.setattr(settings, "coupon_max_posts_per_coupon", 1)
    agent = make_agent(MlService(ITEMS))
    run(add_coupon(valid_until=NOW + timedelta(hours=1)))
    assert run(CouponJob(agent).run(now=NOW)) == 1

    telegram = FakeTelegram()
    later = NOW + timedelta(hours=2)  # 14:00 em SP: janela aberta, cupom já vencido
    assert run(SchedulerService(telegram).process_pending_posts(later)) == 0
    assert telegram.sent == []
    assert [p.status for p in run(posts())] == ["expired"]


# --- critério próprio dos posts com cupom -----------------------------------


@pytest.mark.parametrize(
    ("offer", "expected"),
    [
        # Sem preço anterior: referência = preço atual. 1000 - 250 = 750 -> 25%.
        (dict(price_now=1000.0), "25"),
        # Preço anterior maior: referência = 2000. 1000 - 250 = 750 -> 62,5%.
        (dict(price_now=1000.0, price_ref=2000.0, price_ref_type="was"), "62.5"),
        # "Anterior" menor que o atual não vale como referência.
        (dict(price_now=1000.0, price_ref=900.0, price_ref_type="was"), "25"),
        # Referência que não é "antes era" do marketplace (ex.: preço de lista) não vale.
        (dict(price_now=1000.0, price_ref=2000.0, price_ref_type="list"), "25"),
    ],
)
def test_desconto_efetivo_cupom_fixo(offer, expected):
    from core.coupon_job import effective_discount

    priced = with_ml_coupon(ml_offer(**offer), coupon_kind="fixed", coupon_value=250.0, coupon_max_discount=None)
    assert effective_discount(priced) == Decimal(expected)


def test_desconto_efetivo_percentual_com_teto():
    from core.coupon_job import effective_discount

    # 30% de 2000 = 600, teto 500: estimado 1500 contra 2000 -> 25%.
    priced = with_ml_coupon(ml_offer(price_now=2000.0))
    assert effective_discount(priced) == Decimal("25")
    assert effective_discount(ml_offer()) is None  # sem cupom do canal


@pytest.mark.parametrize(
    ("price", "rating", "expected"),
    [
        (1100.0, None, "desconto efetivo 12% < 20%"),  # 250 de 1100 = 22,7%? não: fixo 130 abaixo
        (1000.0, None, None),  # 25%, sem nota: passa
        (1000.0, 4.5, None),  # nota boa
        (1000.0, 4.0, None),  # nota no limite
        (1000.0, 3.9, "nota 3.9 < 4.0"),
    ],
)
def test_motivo_de_skip(price, rating, expected, monkeypatch):
    from core.coupon_job import coupon_skip_reason, effective_discount

    monkeypatch.setattr(settings, "coupon_min_effective_discount", 20.0)
    monkeypatch.setattr(settings, "coupon_min_rating", 4.0)
    value = 130.0 if price == 1100.0 else 250.0  # 130/1100 = 11,8% -> "12%"
    priced = with_ml_coupon(ml_offer(price_now=price, rating=rating),
                            coupon_kind="fixed", coupon_value=value, coupon_max_discount=None)
    assert coupon_skip_reason(priced, effective_discount(priced)) == expected


def test_minimo_configuravel(monkeypatch):
    from core.coupon_job import coupon_skip_reason, effective_discount

    priced = with_ml_coupon(ml_offer(price_now=1000.0), coupon_kind="fixed", coupon_value=250.0,
                            coupon_max_discount=None)
    monkeypatch.setattr(settings, "coupon_min_effective_discount", 30.0)
    assert coupon_skip_reason(priced, effective_discount(priced)) == "desconto efetivo 25% < 30%"


def test_produto_de_campanha_sem_nota_nem_vendas_passa_sem_o_score(fresh_db, coupons_on):
    # Página de campanha: sem nota e sem vendas, o score normal do ML ficaria abaixo de 75.
    items = [ml_item("MLB3001", "Fone Bluetooth Campanha", 1000.0, nota=None, vendas=None, desconto=None)]
    agent = make_agent(MlService(items))
    run(add_coupon(min_purchase=1.0))  # R$250 OFF em 1000 = 25%
    assert run(CouponJob(agent).run(now=NOW)) == 1
    assert [p.item_id for p in run(posts())] == ["MLB3001"]


def test_desconto_efetivo_baixo_e_nota_baixa_pulam(fresh_db, coupons_on, caplog_loguru):
    items = [
        ml_item("MLB3001", "Fone Bluetooth Caro", 2000.0),  # 250 de 2000 = 12,5%
        ml_item("MLB3002", "Fone Bluetooth Ruim", 1000.0, nota=3.5),  # 25%, nota baixa
        ml_item("MLB3003", "Fone Bluetooth Bom", 1000.0, nota=None),  # 25%, sem nota
    ]
    agent = make_agent(MlService(items))
    run(add_coupon(min_purchase=1.0))
    assert run(CouponJob(agent).run(now=NOW)) == 1
    assert [p.item_id for p in run(posts())] == ["MLB3003"]
    assert "🎟️ [SKIP] desconto efetivo 12% < 20%: Fone Bluetooth Caro" in caplog_loguru.text
    assert "🎟️ [SKIP] nota 3.5 < 4.0: Fone Bluetooth Ruim" in caplog_loguru.text


def test_ordem_por_desconto_efetivo(fresh_db, coupons_on, monkeypatch):
    monkeypatch.setattr(settings, "coupon_max_posts_per_coupon", 2)
    items = [
        ml_item("MLB4001", "Fone Bluetooth Gamer", 1000.0),  # 25%
        ml_item("MLB4002", "Caixa de Som Portátil", 1000.0, preco_anterior=1250.0),  # 40%
        ml_item("MLB4003", "Mouse Gamer Sem Fio", 1000.0, preco_anterior=2500.0),  # 70%
    ]
    agent = make_agent(MlService(items))
    run(add_coupon(min_purchase=1.0))
    assert run(CouponJob(agent).run(now=NOW)) == 2
    assert [p.item_id for p in run(posts())] == ["MLB4003", "MLB4002"]


def test_legenda_sem_nota_omite_a_estrela():
    sem = build_offer_caption(with_ml_coupon(ml_offer(rating=None)), "", "l", now=NOW)
    com = build_offer_caption(with_ml_coupon(ml_offer(rating=4.6)), "", "l", now=NOW)
    assert "⭐" not in sem
    assert "⭐ 4.6/5" in com
