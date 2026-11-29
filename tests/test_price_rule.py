"""Etapa 2: regra de queda real com histórico próprio (TDD)."""
from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta

import pytest

from services.price_history import evaluate, get_observations, is_real_promotion, record_observations

TODAY = "2026-11-28"
NOW = datetime(2026, 11, 28, 15, 0, tzinfo=UTC)


def days_ago(n: int) -> str:
    return (date.fromisoformat(TODAY) - timedelta(days=n)).isoformat()


# 100,101,99,100,100,102 em dias distintos, todos com mais de 3 dias.
BASE = [(days_ago(d), p) for d, p in zip((15, 13, 11, 9, 7, 5), (100, 101, 99, 100, 100, 102), strict=True)]


def test_historico_suficiente_e_queda_de_30_por_cento_e_real():
    ok, ref, n = is_real_promotion(70.0, BASE, today=TODAY)
    assert ok is True
    assert ref == pytest.approx(100.0)
    assert n == 6
    res = evaluate(70.0, BASE, today=TODAY)
    assert res.drop_pct == pytest.approx(30.0)
    assert res.is_lowest is True


def test_so_tres_observacoes_nao_e_real():
    ok, ref, n = is_real_promotion(70.0, BASE[:3], today=TODAY)
    assert (ok, n) == (False, 3)


def test_base_que_nao_cobre_7_dias_nao_e_real():
    curta = [(days_ago(d), 100.0) for d in (6, 5, 4, 2, 1)]  # 5 pontos, mas só 6 dias de cobertura
    assert is_real_promotion(70.0, curta, today=TODAY)[0] is False


def test_alta_nos_ultimos_3_dias_nao_infla_a_referencia():
    inflado = BASE + [(days_ago(d), 140.0) for d in (3, 2, 1)]
    ok, ref, _ = is_real_promotion(100.0, inflado, today=TODAY)
    assert ok is False
    assert ref == pytest.approx(100.0)  # a alta recente ficou fora da mediana


def test_queda_menor_que_10_por_cento_nao_e_real():
    assert is_real_promotion(92.0, BASE, today=TODAY)[0] is False
    assert is_real_promotion(90.0, BASE, today=TODAY)[0] is True


def test_observacao_de_hoje_e_fora_da_janela_sao_ignoradas():
    lixo = [(TODAY, 1.0), (days_ago(45), 1000.0)]
    ok, ref, n = is_real_promotion(70.0, BASE + lixo, today=TODAY)
    assert (ok, n) == (True, 6)
    assert ref == pytest.approx(100.0)


def test_menor_preco_so_com_base_suficiente():
    assert evaluate(99.0, BASE, today=TODAY).is_lowest is True
    assert evaluate(99.5, BASE, today=TODAY).is_lowest is False
    assert evaluate(50.0, BASE[:3], today=TODAY).is_lowest is False


def test_sem_historico():
    res = evaluate(70.0, [], today=TODAY)
    assert (res.is_real, res.ref, res.n, res.is_lowest) == (False, None, 0, False)


def test_get_observations_le_so_a_janela_antes_de_hoje(fresh_db):
    from models.offer import Offer

    def offer(price):
        return Offer(source="shopee", item_id="9", title="x", image=None, link_product=None, price_now=price)

    for d, price in ((40, 10.0), (10, 20.0), (1, 30.0), (0, 40.0)):
        asyncio.run(record_observations([offer(price)], now=NOW - timedelta(days=d)))
    obs = asyncio.run(get_observations("shopee", "9", today=TODAY))
    assert sorted(p for _, p in obs) == [20.0, 30.0]


def _seed(prices_by_days_ago):
    from models.offer import Offer

    for d, price in prices_by_days_ago:
        offer = Offer(source="shopee", item_id="1001", title="x", image=None, link_product=None, price_now=price)
        asyncio.run(record_observations([offer], now=datetime.now(UTC) - timedelta(days=d)))


def test_agente_aplica_own_history_com_base_suficiente(fresh_db):
    from models.db import ScheduledPost
    from tests.test_agent_dry_run import NODE, _all, _make_agent

    _seed([(d, 100.0) for d in (15, 13, 11, 9, 7, 5)])
    agent, _ = _make_agent([NODE])  # preço atual 49,90
    assert asyncio.run(agent.run()) == 1
    post = asyncio.run(_all(ScheduledPost))[0]
    assert "PROMOÇÃO" in post.caption and "100,00" in post.caption


def test_agente_sem_base_suficiente_nao_mostra_de(fresh_db):
    from models.db import ScheduledPost
    from tests.test_agent_dry_run import NODE, _all, _make_agent

    _seed([(d, 100.0) for d in (9, 7, 5)])
    agent, _ = _make_agent([NODE])
    assert asyncio.run(agent.run()) == 1
    post = asyncio.run(_all(ScheduledPost))[0]
    assert "PROMOÇÃO" not in post.caption and "100,00" not in post.caption


def test_preco_que_alterna_nao_vira_queda_no_preco_normal():
    """Revisão: alterna R$ 80/120 (mediana 100); R$ 85 é o preço normal dele, não promoção."""
    alterna = [(days_ago(d), p) for d, p in zip((16, 14, 12, 10, 8, 6), (80, 120, 80, 120, 80, 120), strict=True)]
    res = evaluate(85.0, alterna, today=TODAY)
    assert res.drop_pct == pytest.approx(15.0)  # a mediana sozinha diria "queda de 15%"
    assert res.is_real is False  # mas 85 não está no quartil inferior da janela
    assert evaluate(75.0, alterna, today=TODAY).is_real is True  # abaixo do menor preço visto: real


def test_referencia_precisa_de_pontos_suficientes_fora_dos_ultimos_dias():
    # 5 pontos cobrindo 7 dias, mas só 2 deles fora dos últimos 3 dias.
    poucos = [(days_ago(d), 100.0) for d in (8, 5, 3, 2, 1)]
    assert evaluate(60.0, poucos, today=TODAY).is_real is False
    com_base = [(days_ago(d), 100.0) for d in (9, 8, 5, 3, 2)]  # 3 fora dos últimos 3 dias
    assert evaluate(60.0, com_base, today=TODAY).is_real is True
