"""Testes unitários: score determinístico e regra de queda de preço."""
import pytest

from services.scoring import calculate_score, is_real_promotion


class TestCalculateScore:
    def test_score_vendas_maximo(self):
        s = calculate_score(sales=1000, rating=5, discount=100, commission=50)
        assert s == 100

    def test_score_tudo_zero(self):
        s = calculate_score(sales=0, rating=0, discount=0, commission=0)
        assert s == 0

    def test_score_apenas_vendas(self):
        s = calculate_score(sales=500)
        # vendas 500/1000*100 = 50 * peso 0.40 = 20
        assert s == 20

    def test_score_apenas_nota(self):
        s = calculate_score(rating=2.5)
        # nota 2.5/5*100 = 50 * peso 0.30 = 15
        assert s == 15

    def test_score_apenas_desconto(self):
        s = calculate_score(discount=50)
        assert s == 10  # 50 * 0.20

    def test_score_apenas_comissao(self):
        s = calculate_score(commission=25)
        # 25/50*100 = 50 * 0.10 = 5
        assert s == 5

    def test_pesos_somam_100(self):
        s = calculate_score(sales=1000, rating=5, discount=100, commission=50)
        assert s == 100

    def test_pesos_customizados(self):
        # Peso 1.0 em vendas apenas
        s = calculate_score(sales=1000, weight_sales=1.0, weight_rating=0, weight_discount=0, weight_commission=0)
        assert s == 100

    def test_campos_ausentes_valem_zero_esse_componente(self):
        s = calculate_score()
        assert s == 0

    def test_resultado_limitado_a_0_100(self):
        s = calculate_score(sales=10000, rating=5, discount=100, commission=50)
        assert 0 <= s <= 100


class TestIsRealPromotion:
    def test_historico_insuficiente_retorna_falso(self):
        assert is_real_promotion("p1", 10.0, []) is False
        assert is_real_promotion("p1", 10.0, [20.0]) is False

    def test_queda_acima_do_limite_retorna_verdadeiro(self):
        # mediana de [100, 200] = 150; preço 100 -> queda 33.3% >= 20
        assert is_real_promotion("p1", 100.0, [100.0, 200.0]) is True

    def test_queda_abaixo_do_limite_retorna_falso(self):
        # mediana de [100, 200] = 150; preço 125 -> queda 16.7% < 20
        assert is_real_promotion("p1", 125.0, [100.0, 200.0]) is False

    def test_preco_igual_a_mediana_retorna_falso(self):
        assert is_real_promotion("p1", 150.0, [100.0, 200.0]) is False

    def test_limite_customizado(self):
        # mediana 150; preço 135 -> queda 10%; limite 10 -> True
        assert is_real_promotion("p1", 135.0, [100.0, 200.0], min_pct=10) is True
        # limite 15 -> False
        assert is_real_promotion("p1", 135.0, [100.0, 200.0], min_pct=15) is False

    def test_mediana_impar(self):
        # [100, 150, 200] mediana 150; preço 100 -> queda 33.3%
        assert is_real_promotion("p1", 100.0, [100.0, 150.0, 200.0]) is True
