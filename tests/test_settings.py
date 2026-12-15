"""Leitura de TELEGRAM_CHANNELS com mensagens de erro legíveis."""
import pytest
from pydantic import ValidationError

from config.settings import Settings

BASE = {"openrouter_api_key": "x", "telegram_bot_token": "y"}


def _make(raw):
    return Settings(_env_file=None, **BASE, telegram_channels=raw)


def test_json_valido():
    assert _make('{"grupo_pet": "-100123", "tecnologia": "@canal"}').telegram_channels == {
        "grupo_pet": "-100123", "grupo_tecnologia": "@canal",
    }


def test_vazio_vira_dict_vazio():
    assert _make("").telegram_channels == {}


@pytest.mark.parametrize(
    ("raw", "trecho"),
    [
        ('{"pet":"-100…",...}', "texto de exemplo"),
        ("{'pet': '-100123'}", "não é JSON válido"),
        ('{"pet":"-100123",}', "não é JSON válido"),
        ('["-100123"]', "objeto JSON"),
        ('{"jardim":"-100123"}', "não é um grupo"),
        ('{"pet":""}', "sem chat_id"),
    ],
)
def test_erros_legiveis(raw, trecho):
    with pytest.raises(ValidationError, match=trecho):
        _make(raw)


@pytest.mark.parametrize(("field", "value"), [
    ("real_promo_max_percentile", 0), ("real_promo_max_percentile", 150),
    ("real_promo_min_drop_pct", -1), ("repost_min_drop_pct", 100),
    ("near_duplicate_threshold", 0), ("near_duplicate_threshold", 1.5),
    ("score_weight_sales", -0.1), ("watchlist_hour", 24),
    ("price_history_min_points", 0), ("approval_ttl_hours", 0),
])
def test_configuracao_fora_da_faixa_falha_ao_iniciar(field, value):
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **BASE, **{field: value})
