"""Leitura de TELEGRAM_CHANNELS com mensagens de erro legíveis."""
import pytest
from pydantic import ValidationError

from config.settings import Settings

BASE = {"openrouter_api_key": "x", "telegram_bot_token": "y"}


def _make(raw):
    return Settings(_env_file=None, **BASE, telegram_channels=raw)


def test_json_valido():
    assert _make('{"pet": "-100123", "tecnologia": "@canal"}').telegram_channels == {
        "pet": "-100123", "tecnologia": "@canal",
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
        ('{"jardim":"-100123"}', "nichos desconhecidos"),
        ('{"pet":""}', "sem chat_id"),
    ],
)
def test_erros_legiveis(raw, trecho):
    with pytest.raises(ValidationError, match=trecho):
        _make(raw)
