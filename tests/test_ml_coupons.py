"""Parser dos cupons do canal oficial de afiliados do ML (services/ml_coupons.py). Puro, sem rede."""
from __future__ import annotations

from datetime import UTC, date, datetime, time
from decimal import Decimal

import pytest

from services.ml_coupons import TZ, ParsedCoupon, has_coupon_marker, parse_brl, parse_coupons

# Exemplos reais do canal (texto como chega pelo Telegram).
POST_TECH = """🎟️ TECHMELI 👉 R$250 OFF
Tecnologia
Compra mínima: R$2.299
Válido somente hoje, enquanto durarem os estoques, em até 90% da categoria.
🔗 https://bit.ly/4kOsYmy"""

POST_CASA_CONECTA = """🎟️ CASAMELI 👉 10% OFF*
Eletrodomésticos
Compra mínima: R$199 | Desconto máx: R$150

🎟️ CONECTAMELI 👉 8% OFF*
Tecnologia
Compra mínima: R$199 | Desconto máx: R$100

🔗 https://bit.ly/3XiHFVh

*Válidos somente hoje, enquanto durarem os estoques, em até 90% da categoria."""

POST_DESCONTO_ECONOMIA = """🎟️ DESCONTODOML22 👉 22% OFF*
Compra mínima: R$1 | Desconto máx: R$500
🔗 https://bit.ly/4jPriYX

🎟️ SOECONOMIA25 👉 25% OFF
Compra mínima: R$1 | Desconto máx: R$500
Válido até 21.01, enquanto durarem os estoques, em produtos elegíveis.
🔗 https://bit.ly/4txwd3W

*Válidos até 28.12, enquanto durarem os estoques, em produtos elegíveis."""

POSTS_SEM_CUPOM = [
    "Bom dia, afiliados! ☀️ Hoje tem novidade no programa.",
    "🎥 Assista ao vídeo e aprenda a divulgar melhor: https://youtu.be/xyz",
    "💰 Ganhos Extras: comissão em dobro em Beleza até domingo!",
]

# 20/12/2025 10:00 em São Paulo (13:00 UTC).
POSTED = datetime(2025, 12, 20, 13, 0, tzinfo=UTC)


def end_of_day(d: date) -> datetime:
    return datetime.combine(d, time(23, 59, 59), tzinfo=TZ)


def by_code(coupons: list[ParsedCoupon]) -> dict[str, ParsedCoupon]:
    return {c.code: c for c in coupons}


def test_cupom_fixo_com_categoria_e_validade_de_hoje():
    [c] = parse_coupons(POST_TECH, POSTED)
    assert c == ParsedCoupon(
        code="TECHMELI", kind="fixed", value=Decimal("250"), min_purchase=Decimal("2299"),
        max_discount=None, category="Tecnologia", valid_until=end_of_day(date(2025, 12, 20)),
        scope="categoria", link="https://bit.ly/4kOsYmy",
    )
    assert c.valid_until.tzinfo is TZ


def test_dois_cupons_com_asterisco_dividem_link_e_nota():
    coupons = parse_coupons(POST_CASA_CONECTA, POSTED)
    assert [c.code for c in coupons] == ["CASAMELI", "CONECTAMELI"]
    casa, conecta = by_code(coupons)["CASAMELI"], by_code(coupons)["CONECTAMELI"]
    assert (casa.kind, casa.value, casa.min_purchase, casa.max_discount) == (
        "pct", Decimal("10"), Decimal("199"), Decimal("150"))
    assert casa.category == "Eletrodomésticos"
    assert (conecta.value, conecta.max_discount, conecta.category) == (Decimal("8"), Decimal("100"), "Tecnologia")
    for c in coupons:
        assert c.link == "https://bit.ly/3XiHFVh"  # um 🔗 depois de vários blocos vale para todos
        assert c.valid_until == end_of_day(date(2025, 12, 20))  # "*Válidos somente hoje"
        assert c.scope == "categoria"


def test_link_proprio_validade_propria_e_nota_com_asterisco():
    coupons = by_code(parse_coupons(POST_DESCONTO_ECONOMIA, POSTED))
    desconto, economia = coupons["DESCONTODOML22"], coupons["SOECONOMIA25"]

    assert (desconto.kind, desconto.value, desconto.min_purchase, desconto.max_discount) == (
        "pct", Decimal("22"), Decimal("1"), Decimal("500"))
    assert desconto.category is None
    assert desconto.link == "https://bit.ly/4jPriYX"
    assert desconto.valid_until == end_of_day(date(2025, 12, 28))  # da nota "*Válidos até 28.12"
    assert desconto.scope == "elegiveis"

    assert economia.value == Decimal("25")
    assert economia.link == "https://bit.ly/4txwd3W"
    # Validade da própria linha; 21.01 já passou em relação a 20.12 -> ano seguinte.
    assert economia.valid_until == end_of_day(date(2026, 1, 21))
    assert economia.scope == "elegiveis"


@pytest.mark.parametrize("text", POSTS_SEM_CUPOM + [""])
def test_post_sem_cupom_da_lista_vazia(text):
    assert parse_coupons(text, POSTED) == []
    assert not has_coupon_marker(text)


def test_bloco_incompleto_e_ignorado_e_os_outros_ficam():
    text = """🎟️ SEMMINIMO 👉 15% OFF
Moda
Válido somente hoje.

🎟️ COMPLETO10 👉 10% OFF
Compra mínima: R$99
🔗 https://bit.ly/abc"""
    coupons = parse_coupons(text, POSTED)
    assert [c.code for c in coupons] == ["COMPLETO10"]
    assert coupons[0].category is None
    assert has_coupon_marker(text)


@pytest.mark.parametrize(
    "header",
    [
        "🎟️ AB 👉 10% OFF",  # código curto demais
        "🎟️ minusculo 👉 10% OFF",  # código fora de [A-Z0-9]
        "🎟️ ZEROPCT 👉 0% OFF",
        "🎟️ DEMAIS 👉 150% OFF",
        "🎟️ SEMVALOR 👉 OFF",
    ],
)
def test_cabecalho_invalido_nao_vira_cupom(header):
    assert parse_coupons(f"{header}\nCompra mínima: R$1\n🔗 https://bit.ly/x", POSTED) == []


def test_virada_de_ano():
    text = "🎟️ ANONOVO 👉 R$30 OFF\nCompra mínima: R$150\nVálido até 05.01, enquanto durarem os estoques."
    [c] = parse_coupons(text, datetime(2026, 12, 20, 15, 0, tzinfo=UTC))
    assert c.valid_until == end_of_day(date(2027, 1, 5))
    assert c.scope == "desconhecido"


def test_data_futura_no_mesmo_ano_e_ano_explicito():
    text = (
        "🎟️ MESMOANO 👉 R$30 OFF\nCompra mínima: R$150\nVálido até 28.12\n\n"
        "🎟️ COMANO 👉 R$30 OFF\nCompra mínima: R$150\nVálido até 10/02/2027"
    )
    coupons = by_code(parse_coupons(text, POSTED))
    assert coupons["MESMOANO"].valid_until == end_of_day(date(2025, 12, 28))
    assert coupons["COMANO"].valid_until == end_of_day(date(2027, 2, 10))


def test_sem_validade_vale_ate_o_fim_do_dia_do_post_no_fuso_de_sao_paulo():
    # 01:30 UTC de 21/12 ainda é 20/12 em São Paulo.
    text = "🎟️ SEMDATA 👉 5% OFF\nCompra mínima: R$10"
    [c] = parse_coupons(text, datetime(2025, 12, 21, 1, 30, tzinfo=UTC))
    assert c.valid_until == end_of_day(date(2025, 12, 20))
    assert c.link is None and c.scope == "desconhecido"


def test_link_do_bloco_nao_vaza_para_o_proximo():
    text = "🎟️ PRIMEIRO 👉 5% OFF\nCompra mínima: R$10\n🔗 https://bit.ly/um\n\n🎟️ SEGUNDO 👉 5% OFF\nCompra mínima: R$10"
    coupons = by_code(parse_coupons(text, POSTED))
    assert coupons["PRIMEIRO"].link == "https://bit.ly/um"
    assert coupons["SEGUNDO"].link is None


def test_codigo_repetido_na_mesma_mensagem_conta_uma_vez():
    text = "🎟️ DUPLO 👉 5% OFF\nCompra mínima: R$10\n🎟️ DUPLO 👉 5% OFF\nCompra mínima: R$10"
    assert [c.code for c in parse_coupons(text, POSTED)] == ["DUPLO"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("R$2.299", Decimal("2299")),
        ("R$1.299,90", Decimal("1299.90")),
        ("R$ 250", Decimal("250")),
        ("R$1", Decimal("1")),
        ("R$1.234.567", Decimal("1234567")),
        ("R$99,9", Decimal("99.9")),
    ],
)
def test_parse_brl(text, expected):
    assert parse_brl(text) == expected


@pytest.mark.parametrize("text", ["", "R$", "R$ abc", "-10"])
def test_parse_brl_invalido(text):
    with pytest.raises(ValueError):
        parse_brl(text)


def test_posted_at_sem_fuso_e_recusado():
    with pytest.raises(ValueError):
        parse_coupons(POST_TECH, datetime(2025, 12, 20, 10, 0))
