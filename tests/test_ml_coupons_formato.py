"""Variações do formato real do canal de cupons do ML (services/ml_coupons.py).

Exemplos curtos com as formas descritas na especificação do formato; a
validação contra as mensagens reais exportadas do canal fica em
tests/test_ml_coupons_canal.py.
"""
from __future__ import annotations

from datetime import UTC, date, datetime, time
from decimal import Decimal

import pytest

from services.ml_coupons import TZ, ParsedCoupon, parse_coupons, parse_message

# 24/11/2026 10:01 em São Paulo.
POSTED = datetime(2026, 11, 24, 13, 1, tzinfo=UTC)
TODAY = date(2026, 11, 24)


def eod(d: date) -> datetime:
    return datetime.combine(d, time(23, 59, 59), tzinfo=TZ)


def by_code(text: str, posted: datetime = POSTED) -> dict[str, ParsedCoupon]:
    return {c.code: c for c in parse_coupons(text, posted)}


def one(text: str) -> ParsedCoupon:
    [coupon] = parse_coupons(text, POSTED)
    return coupon


# --- cabeçalho ----------------------------------------------------------------

@pytest.mark.parametrize(
    ("header", "kind", "value"),
    [
        ("🎟️ TECHMELI 👉 R$250 OFF", "fixed", Decimal("250")),
        ("🎟️ TECHMELI 👉 R$ 300 OFF", "fixed", Decimal("300")),
        ("🎟️ TECHMELI 👉 30% OFF", "pct", Decimal("30")),
        ("🎟️ TECHMELI 👉 30% off", "pct", Decimal("30")),
        ("🧴 TECHMELI 👉 12% OFF", "pct", Decimal("12")),
        ("💇 TECHMELI 👉 R$1.000 OFF", "fixed", Decimal("1000")),
        ("🚨 TECHMELI 🚨 R$ 300 off", "fixed", Decimal("300")),
    ],
)
def test_cabecalho_com_qualquer_emoji_seta_e_valor(header, kind, value):
    c = one(header)
    assert (c.code, c.kind, c.value) == ("TECHMELI", kind, value)


def test_compra_minima_no_resto_do_cabecalho():
    c = one("🚨 ELETRO300 🚨 R$ 300 off em compras a partir de R$ 2999")
    assert (c.kind, c.value, c.min_purchase) == ("fixed", Decimal("300"), Decimal("2999"))
    assert c.valid_until == eod(TODAY)  # sem validade = fim do dia do post


def test_asterisco_no_fim_do_cabecalho():
    text = "🎟️ COMNOTA 👉 10% OFF*\nCompra mínima: R$1\n\n*Válidos até 30.11"
    assert one(text).valid_until == eod(date(2026, 11, 30))


# --- compra mínima, desconto máximo e categoria -----------------------------

@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Compra mínima: R$2.299", Decimal("2299")),
        ("Compra minima: R$2.299", Decimal("2299")),
        ("Compra mín.: R$2.299", Decimal("2299")),
        ("Compra mín: R$2.299", Decimal("2299")),
        ("Compra min.: R$ 2.299", Decimal("2299")),
        ("Em compras a partir de R$2.499", Decimal("2499")),
        ("Compras acima de R$299,90", Decimal("299.90")),
        ("Sem compra mínima", Decimal("0")),
    ],
)
def test_formas_de_compra_minima(line, expected):
    assert one(f"🎟️ CUPOMX 👉 10% OFF\n{line}").min_purchase == expected


@pytest.mark.parametrize(
    "line",
    ["Desconto máx: R$40", "Desconto máx.: R$ 40", "Desconto max: R$40", "Desconto máximo: R$40"],
)
def test_formas_de_desconto_maximo(line):
    c = one(f"🎟️ CUPOMX 👉 10% OFF\nCompra mínima: R$1 | {line}")
    assert (c.min_purchase, c.max_discount) == (Decimal("1"), Decimal("40"))


def test_categoria_antes_do_pipe():
    c = one("🎟️ OFERTAPRATECH 👉 R$200 OFF\nTech | Compra mínima: R$2.699")
    assert (c.category, c.min_purchase) == ("Tech", Decimal("2699"))


def test_variados_e_sem_categoria():
    assert one("🎟️ QUEROCUPONS30 👉 30% OFF\nVariados | Compra mínima: R$1").category is None
    assert one("🎟️ QUEROCUPONS30 👉 30% OFF\nVariados\nCompra mínima: R$1").category is None


def test_sem_compra_minima_com_pipe_nao_vira_categoria():
    c = one("🎟️ AVANT25 👉 25% OFF\nSem compra mínima | Desconto máx.: R$145")
    assert (c.category, c.min_purchase, c.max_discount) == (None, Decimal("0"), Decimal("145"))


def test_categoria_na_linha_depois_do_cabecalho():
    c = one("🎟️ MOVEIS150 👉 R$150 OFF\nMóveis\nCompra mínima: R$999")
    assert c.category == "Móveis"


@pytest.mark.parametrize("line", ["Compartilhe!", "Recomende!", "Bora de mais umas...", "Não sabe o que recomendar?",
                                  "Uma frase bem comprida que claramente não é o nome de categoria"])
def test_texto_solto_nao_vira_categoria(line):
    assert one(f"🎟️ CUPOMX 👉 10% OFF\n{line}\nCompra mínima: R$1").category is None


def test_padrao_do_post_vale_para_blocos_sem_valores_proprios():
    text = (
        "Bora! Todos com compra mínima de R$1 e desconto máximo de R$500.\n\n"
        "🎟️ PRIMEIRO 👉 20% OFF\n"
        "🎟️ SEGUNDO 👉 15% OFF\n"
        "🎟️ PROPRIO 👉 10% OFF\nCompra mínima: R$99 | Desconto máx: R$50"
    )
    cs = by_code(text)
    assert (cs["PRIMEIRO"].min_purchase, cs["PRIMEIRO"].max_discount) == (Decimal("1"), Decimal("500"))
    assert (cs["SEGUNDO"].min_purchase, cs["SEGUNDO"].max_discount) == (Decimal("1"), Decimal("500"))
    assert (cs["PROPRIO"].min_purchase, cs["PROPRIO"].max_discount) == (Decimal("99"), Decimal("50"))


def test_sem_minimo_em_lugar_nenhum_vale_zero():
    c = one("🎟️ CUPOMX 👉 10% OFF")
    assert (c.min_purchase, c.max_discount, c.category, c.link) == (Decimal("0"), None, None, None)


# --- validade -----------------------------------------------------------------

@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Válido somente hoje", TODAY),
        ("Válido até hoje", TODAY),
        ("Válido somente em 02.12", date(2026, 12, 2)),
        ("Válido somente até 05.12", date(2026, 12, 5)),
        ("Válido até 20.12, enquanto durarem os estoques", date(2026, 12, 20)),
        ("Válido até 10.01", date(2027, 1, 10)),  # antes do post: ano seguinte
        ("Válido até 31.05.27", date(2027, 5, 31)),
        ("Válido até 10/01/2027", date(2027, 1, 10)),
        ("Válidos até 21.01.2027", date(2027, 1, 21)),
    ],
)
def test_formas_de_validade(line, expected):
    assert one(f"🎟️ CUPOMX 👉 10% OFF\n{line}").valid_until == eod(expected)


def test_validade_dentro_do_bloco_vale_so_para_ele():
    text = (
        "🎟️ PRIMEIRO 👉 10% OFF\nVálido até 30.11\n"
        "🎟️ SEGUNDO 👉 10% OFF\nCompra mínima: R$1"
    )
    cs = by_code(text)
    assert cs["PRIMEIRO"].valid_until == eod(date(2026, 11, 30))
    assert cs["SEGUNDO"].valid_until == eod(TODAY)


def test_nota_sem_asterisco_vale_para_os_anteriores_desde_a_nota_anterior():
    # Duas notas no mesmo post (como na mensagem de 02/12 10:01).
    text = (
        "🎟️ CASAELUZ 👉 10% OFF\nCompra mínima: R$1\n"
        "🎟️ UPGRADEHOME 👉 15% OFF\nCompra mínima: R$1\n\n"
        "Válidos somente em 02.12, enquanto durarem os estoques.\n\n"
        "🎟️ MELIOFF35 👉 35% OFF\nCompra mínima: R$1\n"
        "🎟️ MELIVIP35 👉 35% OFF\nCompra mínima: R$1\n\n"
        "Válidos até 23.12, em produtos elegíveis."
    )
    posted = datetime(2026, 12, 2, 13, 1, tzinfo=UTC)
    cs = by_code(text, posted)
    assert cs["CASAELUZ"].valid_until == cs["UPGRADEHOME"].valid_until == eod(date(2026, 12, 2))
    assert cs["MELIOFF35"].valid_until == cs["MELIVIP35"].valid_until == eod(date(2026, 12, 23))
    assert cs["MELIOFF35"].scope == "elegiveis" and cs["CASAELUZ"].scope == "desconhecido"


def test_nota_com_asterisco_so_para_os_marcados():
    text = (
        "Todos com compra mínima de R$1 e desconto máximo de R$500\n\n"
        "🎟️ UNO 👉 10% OFF\n🎟️ DOIS 👉 10% OFF\n🎟️ TRES 👉 10% OFF\n\n"
        "Válidos até 20.12\n\n"
        "🎟️ QUATRO 👉 10% OFF*\n🎟️ CINCO 👉 10% OFF*\n\n"
        "*Válidos até 31.12, nas respectivas categorias"
    )
    cs = by_code(text)
    assert {cs[k].valid_until for k in ("UNO", "DOIS", "TRES")} == {eod(date(2026, 12, 20))}
    assert {cs[k].valid_until for k in ("QUATRO", "CINCO")} == {eod(date(2026, 12, 31))}
    assert cs["QUATRO"].scope == "categoria"
    assert cs["UNO"].min_purchase == Decimal("1") and cs["CINCO"].max_discount == Decimal("500")


def test_nota_sem_asterisco_nao_pega_marcados_quando_ha_nota_com_asterisco():
    text = (
        "🎟️ SIMPLES 👉 10% OFF\n🎟️ MARCADO 👉 10% OFF*\n\n"
        "Válido somente hoje\n\n"
        "*Válidos até 06.12"
    )
    cs = by_code(text)
    assert cs["SIMPLES"].valid_until == eod(TODAY)
    assert cs["MARCADO"].valid_until == eod(date(2026, 12, 6))


@pytest.mark.parametrize(
    "note", [" Válidos até 20.12", "> Válidos até 20.12", "   Válidos até 20.12", " *Válidos até 20.12"]
)
def test_nota_com_prefixo_espaco_ou_citacao(note):
    star = "*" if "*" in note else ""
    text = f"🎟️ QUEROCUPONS30 👉 30% OFF{star}\nVariados | Compra mínima: R$1\n{note}"
    assert one(text).valid_until == eod(date(2026, 12, 20))


@pytest.mark.parametrize(
    ("phrase", "scope"),
    [
        ("da categoria", "categoria"),
        ("das respectivas categorias", "categoria"),
        ("do site", "categoria"),
        ("em produtos elegíveis", "elegiveis"),
        ("em itens elegíveis", "elegiveis"),
        ("enquanto durarem os estoques", "desconhecido"),
    ],
)
def test_escopo(phrase, scope):
    assert one(f"🎟️ CUPOMX 👉 10% OFF\nVálido somente hoje, {phrase}.").scope == scope


# --- link -----------------------------------------------------------------------

def test_link_com_texto_solto_no_meio_vale_para_o_grupo():
    text = (
        "🎟️ UNO 👉 10% OFF\nCompra mínima: R$1\n"
        "🎟️ DOIS 👉 10% OFF\nCompra mínima: R$1\n\n"
        "Não sabe o que recomendar? Chega mais:\n"
        "🔗 https://bit.ly/grupo"
    )
    cs = by_code(text)
    assert list(cs) == ["UNO", "DOIS"]
    assert {c.link for c in cs.values()} == {"https://bit.ly/grupo"}


def test_segundo_link_sem_bloco_pendente_e_ignorado():
    text = (
        "💇 MELIREDKEN 👉 20% OFF\nCompra mínima: R$1\n"
        "🔗 https://bit.ly/primeiro\n"
        "Recomende!\n"
        "🔗 https://bit.ly/segundo"
    )
    assert one(text).link == "https://bit.ly/primeiro"


def test_link_proprio_nao_vaza_e_o_grupo_continua():
    text = (
        "🎟️ GRUPOA 👉 10% OFF*\n🎟️ GRUPOB 👉 10% OFF*\n🔗 https://bit.ly/grupo\n\n"
        "🎟️ MUNDOINFANTIL 👉 15% OFF\nCompra mínima: R$1\nVálido até 10.12\n🔗 https://bit.ly/infantil\n\n"
        "*Válidos até 06.12"
    )
    cs = by_code(text)
    assert cs["GRUPOA"].link == cs["GRUPOB"].link == "https://bit.ly/grupo"
    assert cs["MUNDOINFANTIL"].link == "https://bit.ly/infantil"
    assert cs["MUNDOINFANTIL"].valid_until == eod(date(2026, 12, 10))
    assert cs["GRUPOA"].valid_until == eod(date(2026, 12, 6))


def test_link_antes_da_validade_do_bloco():
    text = (
        "🎟️ CORREAQUIML30 👉 30% OFF\nSem compra mínima\n🔗 https://bit.ly/corre\nVálido até 31.12"
    )
    c = one(text)
    assert (c.link, c.min_purchase, c.valid_until) == ("https://bit.ly/corre", Decimal("0"), eod(date(2026, 12, 31)))


def test_validade_colada_no_link_e_nota_dos_blocos_anteriores():
    # 26/11 18:31: o 🔗 fecha o bloco; a validade logo depois vale para os dois.
    text = (
        "🎟️ MOVEIS150 👉 R$150 OFF\nMóveis | Compra mínima: R$1.000\n🔗 https://bit.ly/moveis\n\n"
        "🎟️ CASA50 👉 R$50 OFF\nCasa & Decor | Compra mínima: R$350\n🔗 https://bit.ly/casa\n"
        "Válidos até 30.11, ou enquanto durarem os estoques, em produtos elegíveis."
    )
    cs = by_code(text)
    assert {(c.valid_until, c.scope) for c in cs.values()} == {(eod(date(2026, 11, 30)), "elegiveis")}
    assert (cs["MOVEIS150"].link, cs["CASA50"].link) == ("https://bit.ly/moveis", "https://bit.ly/casa")


def test_linha_em_branco_fecha_o_bloco():
    # 26/11 18:19: a frase solta depois da linha em branco não é texto do bloco.
    text = (
        "🎟️ ACHADINHO 👉 R$150 OFF\nCompra mín.: R$599\n\n"
        "🎟️ MELHOROFERTA 👉 10% OFF\nCompra mín.: R$199 | Desconto máx: R$200\n\n"
        "São válidos pra até 90% do site, hein:\n🔗 https://bit.ly/grupo\n"
        "Válidos somente hoje, enquanto durarem os estoques, em produtos elegíveis."
    )
    cs = by_code(text)
    assert cs["ACHADINHO"].scope == cs["MELHOROFERTA"].scope == "elegiveis"
    assert cs["ACHADINHO"].valid_until == cs["MELHOROFERTA"].valid_until == eod(TODAY)


def test_link_com_outro_emoji_ou_fora_do_ml_nao_conta():
    text = "🎟️ CUPOMX 👉 10% OFF\n🛍️ https://bit.ly/outro\n🔗 https://tinyurl.com/x\n🔗 https://bit.ly/certo"
    assert one(text).link == "https://bit.ly/certo"


# --- aviso (linhas com cara de cupom que não viraram cupom) ---------------------

@pytest.mark.parametrize(
    "text",
    [
        "Ho-ho-ho 🎁🎟️ chegou a hora!",
        "Hoje tem live com CUPOM! 🎟️ Às 20h no nosso canal.",
        "  /\\_/\\\n ( o.o ) 🎟️\n  > ^ <",
        "Ofertas do dia: De R$ 199 por R$ 99 👉 aproveite",
        "💰 Ganhos Extras: comissão em dobro em Beleza até domingo!",
    ],
)
def test_texto_sem_cabecalho_nao_gera_aviso(text):
    result = parse_message(text, POSTED)
    assert result.coupons == [] and result.suspicious == []


@pytest.mark.parametrize(
    "line",
    ["🎟️ CUPOMNOVO 👉 frete grátis", "🎟️ ZERO 👉 0% OFF", "🎟️ ESTRANHO 👉 R$1.2.3 OFF"],
)
def test_cabecalho_que_nao_vira_cupom_gera_aviso(line):
    text = f"{line}\nCompra mínima: R$1\n\n🎟️ BOM 👉 10% OFF"
    result = parse_message(text, POSTED)
    assert [c.code for c in result.coupons] == ["BOM"]
    assert result.suspicious == [line]


def test_data_impossivel_gera_aviso_e_os_outros_ficam():
    text = "🎟️ RUIM 👉 10% OFF\nVálido até 31.02\n🎟️ BOM 👉 10% OFF"
    result = parse_message(text, POSTED)
    assert [c.code for c in result.coupons] == ["BOM"]
    assert result.suspicious == ["🎟️ RUIM 👉 10% OFF"]


def test_mesmo_codigo_com_outra_validade_sao_dois_cupons():
    text = "🎟️ VIPTECH 👉 12% OFF\nVálido somente hoje\n🎟️ VIPTECH 👉 12% OFF\nVálido até 30.11"
    assert len(parse_coupons(text, POSTED)) == 2
