"""Offer, regras de preço da legenda, cupom e ShopeeAdapter."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.agent as agent_mod
from config.settings import engine
from core.scheduler import SchedulerService
from models.db import ScheduledPost
from models.offer import Offer
from models.schemas import ProductOpportunity
from services.caption import ExpiredCouponError, build_offer_caption, build_post_caption, sanitize_copy
from services.coupons import add_coupon, find_coupon, normalize_code, with_coupon
from services.marketplaces.base import MarketplaceAdapter, MarketplaceError
from services.marketplaces.shopee import ShopeeAdapter, offer_from_shopee
from services.shopee import ShopeeAPIError, ShopeeService

NOW = datetime(2026, 11, 28, 15, 0, tzinfo=UTC)
LINK = "https://s.shopee.com.br/abc"
COPY = "Copy boa 🎧 promoção https://x.com"

# Saída de build_post_caption ANTES do refactor (capturada em 2026-11-28).
GOLDEN = {
    "normal": (
        "<b>Garrafa Térmica &lt;Inox&gt; &amp; Cia</b>\nCopy boa 🎧\n\n💰 R$ 27,99\n"
        "🏷️ 76% de desconto na Shopee\n⭐ 5.0/5\n\n👉 https://s.shopee.com.br/abc"
    ),
    "promo": (
        "<b>Fone</b>\nCopy boa 🎧 promoção\n\n🔻 <b>PROMOÇÃO</b>: preço abaixo do habitual\n"
        "💰 R$ 1.234,50\n🏷️ 35% de desconto na Shopee\n⭐ 4.8/5\n\n👉 https://s.shopee.com.br/abc"
    ),
    "sem_desconto": "<b>Cabo</b>\nCopy boa 🎧\n\n💰 R$ 10,00\n\n👉 https://s.shopee.com.br/abc",
}


def _offer(**kw) -> Offer:
    base = dict(
        source="shopee", item_id="1", title="Fone", image="https://cdn/x.jpg",
        link_product="https://shopee.com.br/product/1/2", price_now=80.0,
    )
    return Offer(**{**base, **kw})


# --- regressão: a Shopee imprime o mesmo que antes ---

@pytest.mark.parametrize(
    ("case", "product", "promo"),
    [
        ("normal", dict(product_name="Garrafa Térmica <Inox> & Cia", score=86, price=27.99, discount=76,
                        rating=4.96), False),
        ("promo", dict(product_name="Fone", score=80, price=1234.5, discount=35.4, rating=4.76), True),
        ("sem_desconto", dict(product_name="Cabo", score=80, price=10.0, discount=0, rating=None), False),
    ],
)
def test_legenda_shopee_igual_a_de_antes(case, product, promo):
    assert build_post_caption(ProductOpportunity(**product), COPY, LINK, promo) == GOLDEN[case]


def test_offer_da_shopee_gera_a_mesma_legenda_que_o_modelo_antigo():
    node = {"itemId": "9", "productName": "Garrafa Térmica <Inox> & Cia", "price": 27.99,
            "discount": 76, "ratingStar": 4.96, "imageUrl": "https://cdn/x.jpg",
            "productLink": "https://shopee.com.br/product/1/9"}
    assert build_offer_caption(offer_from_shopee(node), COPY, LINK) == GOLDEN["normal"]


# --- regra "de R$ X por R$ Y" ---

def test_de_por_so_com_historico_proprio_riscado_e_com_nota():
    cap = build_offer_caption(_offer(price_ref=100.0, price_ref_type="own_history"), "", LINK)
    assert "💰 <s>R$ 100,00</s> → <b>R$ 80,00</b> <i>(preço mediano dos últimos 30 dias)</i>" in cap


@pytest.mark.parametrize("ref_type", ["was", "lowest"])
def test_preco_informado_pelo_marketplace_nunca_vira_de(ref_type):
    # Regra nova: só o histórico próprio vira "de"; "antes era" do marketplace não.
    cap = build_offer_caption(_offer(price_ref=100.0, price_ref_type=ref_type), "", LINK)
    assert "<s>" not in cap and "R$ 100,00" not in cap
    assert "💰 R$ 80,00" in cap


def test_menor_preco_da_janela():
    cap = build_offer_caption(_offer(price_is_lowest=True), "", LINK)
    assert "📉 Menor preço dos últimos 30 dias" in cap
    assert "Menor preço" not in build_offer_caption(_offer(), "", LINK)


@pytest.mark.parametrize("ref_type", ["list", "seller_discount", "none"])
def test_so_preco_atual_para_referencias_fracas(ref_type):
    cap = build_offer_caption(_offer(price_ref=100.0, price_ref_type=ref_type, discount_pct=20), "", LINK)
    assert "de R$" not in cap and " por " not in cap
    assert "💰 R$ 80,00" in cap


def test_list_nao_mostra_percentual_e_seller_discount_mostra():
    assert "% de desconto" not in build_offer_caption(
        _offer(price_ref=100.0, price_ref_type="list", discount_pct=20), "", LINK
    )
    assert "20% de desconto na Shopee" in build_offer_caption(
        _offer(price_ref_type="seller_discount", discount_pct=20), "", LINK
    )


def test_referencia_menor_ou_igual_ao_preco_nao_vira_de_por():
    for ref in (80.0, 70.0):
        cap = build_offer_caption(_offer(price_ref=ref, price_ref_type="was"), "", LINK)
        assert "de R$" not in cap


def test_promocao_own_history_so_com_regra_real():
    assert "PROMOÇÃO" in build_offer_caption(_offer(price_ref=100.0, price_ref_type="own_history"), "", LINK)
    assert "PROMOÇÃO" not in build_offer_caption(_offer(price_ref=100.0, price_ref_type="was"), "", LINK)


def test_rotulo_do_marketplace():
    offer = _offer(source="mercadolivre", price_ref_type="seller_discount", discount_pct=10)
    cap = build_offer_caption(offer, "", LINK)
    assert "10% de desconto no Mercado Livre" in cap
    cap = build_offer_caption(_offer(source="amazon", price_ref_type="seller_discount", discount_pct=10), "", LINK)
    assert "10% de desconto na Amazon" in cap


# --- Offer ---

def test_offer_valida_enums_e_datas():
    with pytest.raises(ValueError, match="source"):
        _offer(source="aliexpress")
    with pytest.raises(ValueError, match="price_ref_type"):
        _offer(price_ref_type="msrp")
    with pytest.raises(ValueError, match="deal_kind"):
        _offer(deal_kind="mega")
    with pytest.raises(ValueError, match="deal_ends_at"):
        _offer(deal_kind="flash")
    with pytest.raises(ValueError, match="fuso"):
        _offer(coupon_code="X10", coupon_valid_until=datetime(2030, 1, 1))
    with pytest.raises(ValueError, match="rating"):
        _offer(rating=9)


# --- cupom ---

def test_cupom_valido_aparece_com_codigo_do_banco():
    offer = _offer(coupon_code="FONE10", coupon_min_value=50.0, coupon_valid_until=NOW + timedelta(hours=5))
    cap = build_offer_caption(offer, "", LINK, now=NOW)
    assert "🎟️ Cupom: <code>FONE10</code> (compras a partir de R$ 50,00)" in cap
    assert "⏳ Cupom válido até 28/11 às 17:00" in cap  # 20:00 UTC = 17:00 em São Paulo


@pytest.mark.parametrize("valid_until", [NOW - timedelta(minutes=1), NOW, None])
def test_cupom_vencido_ou_sem_validade_nao_gera_post(valid_until):
    offer = _offer(coupon_code="FONE10", coupon_valid_until=valid_until)
    with pytest.raises(ExpiredCouponError):
        build_offer_caption(offer, "", LINK, now=NOW)


def test_llm_nao_consegue_inventar_cupom():
    out = sanitize_copy("Use o cupom FAKE50 e o código: XYZ99 agora!", is_promo=False)
    assert "FAKE50" not in out and "XYZ99" not in out
    assert "cupom" not in out.lower()
    cap = build_offer_caption(_offer(), "Aproveite o cupom GRATIS100!", LINK)
    assert "GRATIS100" not in cap and "🎟️" not in cap


def test_normalize_code():
    assert normalize_code(" fone-10 ") == "FONE-10"
    for bad in ("", "ab", "com espaço", "x" * 31, "<b>X</b>"):
        with pytest.raises(ValueError):
            normalize_code(bad)


def test_add_coupon_recusa_validade_no_passado(fresh_db):
    with pytest.raises(ValueError, match="futuro"):
        asyncio.run(add_coupon("FONE10", NOW - timedelta(days=1), now=NOW))
    with pytest.raises(ValueError, match="fuso"):
        asyncio.run(add_coupon("FONE10", datetime(2030, 1, 1)))


def test_find_coupon_prefere_o_mais_especifico_e_respeita_minimo(fresh_db):
    future = datetime.now(UTC) + timedelta(days=2)
    asyncio.run(add_coupon("GERAL5", future))
    asyncio.run(add_coupon("PET10", future, niche="pet"))
    asyncio.run(add_coupon("ITEM15", future, item_id="1", niche="pet"))
    asyncio.run(add_coupon("CARO20", future, item_id="1", min_value=500.0))

    offer = _offer()
    assert asyncio.run(find_coupon(offer, "pet")).code == "ITEM15"
    assert asyncio.run(find_coupon(_offer(item_id="2"), "pet")).code == "PET10"
    assert asyncio.run(find_coupon(_offer(item_id="2"), "moda")).code == "GERAL5"
    assert asyncio.run(find_coupon(_offer(item_id="2", source="mercadolivre"), "moda")) is None


def test_find_coupon_ignora_vencidos(fresh_db):
    soon = datetime.now(UTC) + timedelta(seconds=5)
    asyncio.run(add_coupon("CURTO", soon))
    assert asyncio.run(find_coupon(_offer(), None, now=soon + timedelta(seconds=1))) is None


def test_with_coupon_copia_dados_do_banco():
    class C:
        code, min_value, valid_until = "ABC", 10.0, datetime(2030, 1, 1)

    offer = with_coupon(_offer(), C())
    assert (offer.coupon_code, offer.coupon_min_value) == ("ABC", 10.0)
    assert offer.coupon_valid_until.tzinfo is not None
    assert with_coupon(_offer(), None).coupon_code is None


def test_scheduler_nao_envia_post_com_cupom_vencido(fresh_db):
    async def add(code, valid_until):
        async with AsyncSession(engine) as s:
            s.add(ScheduledPost(
                product_name=code or "sem cupom", channel_id="-100tec", image_url="https://cdn/x.jpg",
                caption="c", scheduled_time=NOW, created_at=NOW, status="pending",
                coupon_code=code, coupon_valid_until=valid_until,
            ))
            await s.commit()

    asyncio.run(add("VENCIDO", NOW - timedelta(minutes=1)))
    asyncio.run(add("SEMDATA", None))

    class Tg:
        sent = []

        async def send_photo(self, chat_id, photo_url, caption):
            self.sent.append(caption)
            return 1

    tg = Tg()
    asyncio.run(SchedulerService(tg).process_pending_posts(NOW))
    assert tg.sent == []

    async def statuses():
        async with AsyncSession(engine) as s:
            return sorted(p.status for p in (await s.execute(select(ScheduledPost))).scalars())

    assert asyncio.run(statuses()) == ["expired", "expired"]


# --- adapter ---

def test_shopee_adapter_implementa_a_interface():
    assert issubclass(ShopeeAdapter, MarketplaceAdapter)
    assert issubclass(ShopeeAPIError, MarketplaceError)
    assert ShopeeAdapter.supports_flash is False


def test_offer_from_shopee_mapeia_campos():
    offer = offer_from_shopee({
        "itemId": "9", "shopId": "8", "productName": "X", "price": 10.5, "discount": 30,
        "ratingStar": 4.5, "sales": 7, "commission": 1.2, "imageUrl": "i", "productLink": "p", "offerLink": "o",
    })
    assert (offer.source, offer.item_id, offer.shop_id, offer.price_now) == ("shopee", "9", "8", 10.5)
    assert (offer.price_ref, offer.price_ref_type, offer.discount_pct) == (None, "seller_discount", 30.0)
    assert offer_from_shopee({"itemId": "1", "productName": "Y", "discount": 0}).price_ref_type == "none"


def test_shopee_adapter_busca_link_e_descarta_invalidos():
    nodes = [
        {"itemId": 1, "productName": "Bom", "price": "10", "ratingStar": "4.5", "productLink": "https://shopee.com.br/p/1"},
        {"itemId": 2, "productName": "Nota inválida", "ratingStar": "9"},
    ]
    calls = []

    def handler(request):
        body = request.content.decode()
        calls.append(body)
        if "generateShortLink" in body:
            return httpx.Response(200, json={"data": {"generateShortLink": {"shortLink": "https://s.shopee.com.br/z"}}})
        return httpx.Response(200, json={"data": {"productOfferV2": {"nodes": nodes}}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = ShopeeService(app_id="a", secret="s", http_client=http)
    adapter = ShopeeAdapter(service)
    try:
        offers = asyncio.run(adapter.search_offers("fone"))
        assert [o.title for o in offers] == ["Bom"]
        assert asyncio.run(adapter.make_affiliate_link(offers[0], ["tg", "pet", "p1"])) == "https://s.shopee.com.br/z"
        with pytest.raises(ValueError, match="shop_id"):
            asyncio.run(adapter.get_offer("1"))
        with pytest.raises(NotImplementedError):
            asyncio.run(adapter.search_flash_offers())
    finally:
        asyncio.run(adapter.aclose())


def test_agente_anexa_cupom_do_banco_no_post(fresh_db):
    from tests.test_agent_dry_run import NODE, _all, _make_agent

    asyncio.run(add_coupon("TEC10", datetime.now(UTC) + timedelta(days=1), niche="grupo_tecnologia"))
    asyncio.run(add_coupon("PET10", datetime.now(UTC) + timedelta(days=1), niche="grupo_pet"))
    agent, _ = _make_agent([NODE])
    assert asyncio.run(agent.run()) == 1
    post = asyncio.run(_all(ScheduledPost))[0]
    esperado = {"grupo_tecnologia": "TEC10", "grupo_pet": "PET10"}[post.niche]
    assert post.coupon_code == esperado
    assert f"<code>{esperado}</code>" in post.caption
    assert post.source == "shopee" and post.deal_kind == "regular"
    assert agent_mod.dedup_key(offer_from_shopee({"itemId": "1001", "productName": "x"})) == "1001"


def test_notas_de_preco_usam_os_dias_que_o_historico_cobre():
    from services.caption import build_offer_caption

    offer = Offer(source="shopee", item_id="1", title="Fone", image=None, link_product=None, price_now=70.0,
                  price_ref=100.0, price_ref_type="own_history", price_is_lowest=True, price_ref_days=8)
    cap = build_offer_caption(offer, "", "https://s.shopee.com.br/x")
    assert "(preço mediano dos últimos 8 dias)" in cap
    assert "Menor preço dos últimos 8 dias" in cap
    assert "30 dias" not in cap
