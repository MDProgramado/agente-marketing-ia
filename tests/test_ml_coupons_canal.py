"""Parser de cupons contra as mensagens reais do canal de afiliados do ML.

A fixture ``tests/fixtures/ml_canal_cupons.txt`` é a exportação do canal de
24/11/2026 a 04/12/2026: 90 mensagens, cada uma começando com
``[DD/MM/AAAA HH:MM] Afiliados e Criadores Mercado Livre Brasil 🇧🇷: `` (data
e hora em America/Sao_Paulo = ``posted_at``).

Contagem documentada: 154 cupons em 62 mensagens. É o mesmo número que a regex
simples ``[A-Z0-9]{3,}\\s*(👉|🚨)`` acha no arquivo (154 cabeçalhos em 62
mensagens): cada cabeçalho vira exatamente um cupom, nenhum código se repete
com a mesma validade dentro de uma mensagem e nenhuma linha fica de fora.
"""
from __future__ import annotations

import re
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path

import pytest

from services.ml_coupons import TZ, ParsedCoupon, ParseResult, has_coupon_header, parse_message

FIXTURE = Path(__file__).parent / "fixtures" / "ml_canal_cupons.txt"
MESSAGE_RE = re.compile(
    r"^\[(\d{2})/(\d{2})/(\d{4}) (\d{2}):(\d{2})\] Afiliados e Criadores Mercado Livre Brasil 🇧🇷: ?(.*)$"
)
SIMPLE_HEADER_RE = re.compile(r"[A-Z0-9]{3,}\s*(?:👉|🚨)")

TOTAL_MESSAGES = 90
TOTAL_COUPONS = 154
MESSAGES_WITH_COUPONS = 62


def load_messages() -> dict[str, tuple[datetime, str]]:
    """{"DD/MM HH:MM": (posted_at, texto)} na ordem do arquivo."""
    messages: list[tuple[datetime, list[str]]] = []
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        match = MESSAGE_RE.match(line)
        if match:
            day, month, year, hour, minute, rest = match.groups()
            posted = datetime(int(year), int(month), int(day), int(hour), int(minute), tzinfo=TZ)
            messages.append((posted, [rest]))
        else:
            assert messages, "o arquivo deve começar com o cabeçalho de uma mensagem"
            messages[-1][1].append(line)
    return {f"{posted:%d/%m %H:%M}": (posted, "\n".join(lines)) for posted, lines in messages}


MESSAGES = load_messages()


def parse(key: str) -> ParseResult:
    posted, text = MESSAGES[key]
    return parse_message(text, posted)


def eod(day: str) -> datetime:
    d, m, y = (int(p) for p in day.split("/"))
    return datetime.combine(date(y, m, d), time(23, 59, 59), tzinfo=TZ)


def cupom(code, kind, value, min_purchase, max_discount, category, until, scope, link) -> ParsedCoupon:
    return ParsedCoupon(
        code=code,
        kind=kind,
        value=Decimal(value),
        min_purchase=Decimal(min_purchase),
        max_discount=Decimal(max_discount) if max_discount is not None else None,
        category=category,
        valid_until=eod(until),
        scope=scope,
        link=f"https://bit.ly/{link}" if link else None,
    )


# --- arquivo inteiro ------------------------------------------------------------

def test_fixture_tem_as_90_mensagens():
    assert len(MESSAGES) == TOTAL_MESSAGES  # e nenhuma data/hora repetida


def test_todas_as_mensagens_sem_excecao_e_total_documentado():
    coupons = 0
    with_coupons = 0
    for key in MESSAGES:
        result = parse(key)
        coupons += len(result.coupons)
        with_coupons += bool(result.coupons)
    assert (coupons, with_coupons) == (TOTAL_COUPONS, MESSAGES_WITH_COUPONS)


def test_total_bate_com_a_regex_simples_mensagem_a_mensagem():
    simple_total = 0
    for key, (_, text) in MESSAGES.items():
        simple = len(SIMPLE_HEADER_RE.findall(text))
        simple_total += simple
        assert len(parse(key).coupons) == simple, key
    assert simple_total == TOTAL_COUPONS


def test_nenhuma_mensagem_gera_aviso():
    # Sem cabeçalho de cupom não há aviso; e no arquivo todo cabeçalho virou cupom.
    for key, (_, text) in MESSAGES.items():
        result = parse(key)
        assert result.suspicious == [], key
        assert has_coupon_header(text) == bool(result.coupons), key


@pytest.mark.parametrize(
    "key",
    [
        "25/11 10:45",  # aviso de live
        "26/11 00:06",  # ofertas "De R$ por R$"
        "27/11 13:56",  # arte em ASCII com 🎟️
        "01/12 12:02",  # Ganhos Extras
        "03/12 12:00",  # Ganhos Extras
    ],
)
def test_mensagens_sem_cupom(key):
    result = parse(key)
    assert (result.coupons, result.suspicious) == ([], [])


def test_cupom_solto_no_texto_nao_conta_mas_os_do_post_sim():
    # 26/11 14:01: a primeira linha termina em "CUPOM! 🎟️" e não é cabeçalho.
    _, text = MESSAGES["26/11 14:01"]
    assert "CUPOM! 🎟️" in text
    result = parse("26/11 14:01")
    assert [c.code for c in result.coupons] == ["OFERTAVIP", "DESCONTOHOJE"]
    assert result.suspicious == []


# --- mensagens com asserts explícitos ----------------------------------------------

EXPECTED: dict[str, list[ParsedCoupon]] = {
    # "Em compras a partir de R$2.499"; TECHHOME* com a nota das respectivas
    # categorias; o 🔗 do grupo vale para os três.
    "24/11 10:01": [
        cupom("DESCONTOSMELI", "pct", 10, 199, 200, None, "24/11/2026", "elegiveis", "4fqZ309"),
        cupom("QUEROOFFHOJE", "fixed", 250, 2499, None, None, "24/11/2026", "elegiveis", "4fqZ309"),
        cupom("TECHHOME", "pct", 10, 199, 200, "Tecnologia", "24/11/2026", "categoria", "4fqZ309"),
    ],
    # "Variados |" = sem categoria; nota " Válidos até 20.12" com espaço antes.
    "24/11 11:00": [
        cupom("MELIVIP15", "pct", 15, 1, 500, None, "20/12/2026", "elegiveis", "497v9dQ"),
        cupom("QUEROCUPONS30", "pct", 30, 1, 500, None, "20/12/2026", "elegiveis", "4AOoXDt"),
        cupom("CUPOMDOML25", "pct", 25, 1, 500, None, "20/12/2026", "elegiveis", "3VJyH2P"),
    ],
    # "Tech | Compra mínima: R$2.699"; o 🔗 vem depois de "Compartilhe!".
    "24/11 13:02": [
        cupom("OFERTAPRATECH", "fixed", 300, 2699, None, "Tech", "24/11/2026", "categoria", "3XJ4m51"),
    ],
    # Mínimo 1 e máximo 500 da frase do post; 3 até 20.12 e os 4 com * até 31.12.
    "25/11 11:02": [
        cupom("PRECINHO30", "pct", 30, 1, 500, None, "20/12/2026", "elegiveis", "4tfwngc"),
        cupom("SOUVIP30", "pct", 30, 1, 500, None, "20/12/2026", "elegiveis", "4j4CtLP"),
        cupom("CUPOMNOML25", "pct", 25, 1, 500, None, "20/12/2026", "elegiveis", "4tiKykS"),
        cupom("TUDODEBOM30", "pct", 30, 1, 500, None, "31/12/2026", "elegiveis", "4j6bOyi"),
        cupom("MELHORNOML25", "pct", 25, 1, 500, None, "31/12/2026", "elegiveis", "4tiL9D8"),
        cupom("ECONOMIAML30", "pct", 30, 1, 500, None, "31/12/2026", "elegiveis", "4iZP8Q4"),
        cupom("QUEROJA30", "pct", 30, 1, 500, None, "31/12/2026", "elegiveis", "4jy6Jzd"),
    ],
    # "Sem compra mínima | Desconto máx.: R$145"; sem validade = fim do dia.
    "25/11 18:09": [
        cupom("AVANT25", "pct", 25, 0, 145, None, "25/11/2026", "desconhecido", "3VKnCP6"),
    ],
    # Categoria na linha do mínimo; a validade logo depois do último 🔗 vale
    # para os dois.
    "26/11 18:31": [
        cupom("MOVEIS150", "fixed", 150, 1000, None, "Móveis", "30/11/2026", "elegiveis", "4fXYew3"),
        cupom("CASA50", "fixed", 50, 350, None, "Casa & Decor", "30/11/2026", "elegiveis", "4ldzvau"),
    ],
    # "Desconto máx: R$ 40"; "itens elegíveis".
    "26/11 20:35": [
        cupom("SOHOJE", "pct", 20, 79, 100, None, "26/11/2026", "elegiveis", "4BhXv1h"),
        cupom("BELEZAPREMIUM", "pct", 20, 99, 40, None, "26/11/2026", "elegiveis", "48DrMey"),
    ],
    # 🚨 e "R$ 300 off em compras a partir de R$ 2999"; sem validade = fim do dia.
    "27/11 00:17": [
        cupom("ELETRO300", "fixed", 300, 2999, None, None, "27/11/2026", "desconhecido", "4jhWEGm"),
    ],
    # CORREAQUIML até 31.05.27; PRECINHOBLACK* e HORABLACK* com "*Válidos somente hoje".
    "27/11 10:02": [
        cupom("PRECINHOBLACK", "fixed", 300, 1999, None, None, "27/11/2026", "elegiveis", "4je22dE"),
        cupom("HORABLACK", "pct", 20, 79, 100, None, "27/11/2026", "elegiveis", "4je22dE"),
        cupom("CORREAQUIML", "pct", 30, 1, 500, None, "31/05/2027", "elegiveis", "4jcQF5K"),
        cupom("TEMOFERTA", "pct", 30, 1, 500, None, "31/05/2027", "elegiveis", "4A5scX7"),
    ],
    # "Compra mín: R$1.199"; o segundo 🔗 (sem bloco pendente) é ignorado.
    "27/11 21:01": [
        cupom("BLACKHOJE", "pct", 15, 1199, 350, None, "27/11/2026", "elegiveis", "4AbhRJ5"),
        cupom("OFERTAJA35", "pct", 35, 1, 500, None, "23/12/2026", "elegiveis", "4AbhRJ5"),
    ],
    # CORREAQUIML30: sem mínimo = 0, 🔗 antes da validade (31.12); os 5 com *
    # até 20.12. O post não traz "compra mínima de"/"desconto máximo de".
    "28/11 10:01": [
        cupom("CORREAQUIML30", "pct", 30, 0, None, None, "31/12/2026", "elegiveis", "4zLekAa"),
        cupom("PROMOFLASH18", "pct", 18, 0, None, None, "20/12/2026", "elegiveis", "3XRznDV"),
        cupom("CHEGUEIML25", "pct", 25, 0, None, None, "20/12/2026", "elegiveis", "4jfKr4K"),
        cupom("CORREAQUIML25", "pct", 25, 0, None, None, "20/12/2026", "elegiveis", "4AP55A6"),
        cupom("QUEROPROMOS22", "pct", 22, 0, None, None, "20/12/2026", "elegiveis", "4ANwv9i"),
        cupom("CORREPROAPP25", "pct", 25, 0, None, None, "20/12/2026", "elegiveis", "4zQjhaV"),
    ],
    # 🧴 e 💇; "Compras acima de R$299,90"; MELIREDKEN com dois 🔗: fica o primeiro.
    "28/11 11:01": [
        cupom("SKINCARE30", "pct", 30, "299.90", None, None, "28/11/2026", "desconhecido", "4AXerd1"),
        cupom("MELIREDKEN", "fixed", 20, 99, None, None, "28/11/2026", "desconhecido", "4zR2hl8"),
    ],
    # Os 4 com * até 06.12 (🔗 do grupo); MUNDOINFANTIL com 🔗 e validade próprios.
    "01/12 10:31": [
        cupom("OBRAPRO", "pct", 10, 129, 40, "Indústria e Comércio", "06/12/2026", "categoria", "4zYCG9Z"),
        cupom("LARCOMESTILO", "pct", 8, 129, 30, "Casa & Decor", "06/12/2026", "categoria", "4zYCG9Z"),
        cupom("RODALIVRE", "pct", 8, 129, 30, "Acessórios para Veículos", "06/12/2026", "categoria", "4zYCG9Z"),
        cupom("CUIDADOESSENCIAL", "pct", 10, 129, 50, "Saúde", "06/12/2026", "categoria", "4zYCG9Z"),
        cupom("MUNDOINFANTIL", "pct", 12, 129, 50, "Brinquedos e Bebês", "06/12/2026", "elegiveis", "3VZpTGc"),
    ],
    # LEVEAGORA35 até 10.01 (antes do post = ano seguinte).
    "01/12 14:30": [
        cupom("BOMDEMAIS30", "pct", 30, 1, 500, None, "26/12/2026", "elegiveis", "4tv3RHB"),
        cupom("COMMELI30", "pct", 30, 1, 500, None, "26/12/2026", "elegiveis", "4AmZam8"),
        cupom("LEVEAGORA35", "pct", 35, 1, 500, None, "10/01/2027", "elegiveis", "3V672sO"),
    ],
    # Duas notas: "somente em 02.12" (logo depois do 🔗) e "até 23.12".
    "02/12 10:01": [
        cupom("CASAELUZ", "pct", 10, 199, 150, "Eletrodoméstico", "02/12/2026", "categoria", "4Cz8wMQ"),
        cupom("UPGRADEHOME", "pct", 8, 199, 100, "Tech", "02/12/2026", "categoria", "4Cz8wMQ"),
        cupom("MELIOFF35", "pct", 35, 1, 500, None, "23/12/2026", "elegiveis", "4jJDbzH"),
        cupom("MELIVIP35", "pct", 35, 1, 500, None, "23/12/2026", "elegiveis", "4tvJJVL"),
    ],
    # Nota com prefixo "> ".
    "03/12 14:04": [
        cupom("SUPERPROMO35", "pct", 35, 1, 500, None, "23/12/2026", "elegiveis", "4A3wHki"),
        cupom("OFERTAJA35", "pct", 35, 1, 500, None, "23/12/2026", "elegiveis", "3VnZd1K"),
    ],
    # PROMOTECHCASA com validade depois do 🔗; os 4 com * até 21.01 (ano seguinte).
    "04/12 10:01": [
        cupom("PROMOTECHCASA", "pct", 10, 199, 150, "Eletrodomésticos", "04/12/2026", "categoria", "4g8zBNg"),
        cupom("ECONOMIZEI22", "pct", 22, 1, 500, None, "21/01/2027", "elegiveis", "4jew9CX"),
        cupom("PEGUEISEU30", "pct", 30, 1, 500, None, "21/01/2027", "elegiveis", "4jewci7"),
        cupom("MELIVIP18", "pct", 18, 1, 500, None, "21/01/2027", "elegiveis", "4lpMJkv"),
        cupom("APROVEITA22", "pct", 22, 1, 500, None, "21/01/2027", "elegiveis", "3VnMpsb"),
    ],
}


@pytest.mark.parametrize("key", list(EXPECTED))
def test_mensagem(key):
    result = parse(key)
    assert result.suspicious == []
    assert result.coupons == EXPECTED[key]
