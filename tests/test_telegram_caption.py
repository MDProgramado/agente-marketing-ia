"""TelegramService.send_photo e montagem da legenda."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import services.telegram as tg_mod
from models.schemas import ProductOpportunity
from services.caption import build_post_caption, format_brl, sanitize_copy
from services.telegram import TelegramError, TelegramService


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def _sleep(_):
        return None

    monkeypatch.setattr(tg_mod.asyncio, "sleep", _sleep)


def _service(handler):
    return TelegramService(httpx.AsyncClient(transport=httpx.MockTransport(handler)), token="123:SECRET")


def test_send_photo_payload():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 77}})

    mid = asyncio.run(_service(handler).send_photo("-100c", "https://cdn/x.jpg", "<b>oi</b>"))
    assert mid == 77
    assert seen["url"].endswith("/sendPhoto")
    assert seen["body"] == {
        "chat_id": "-100c", "photo": "https://cdn/x.jpg", "caption": "<b>oi</b>", "parse_mode": "HTML",
    }


def test_429_respeita_retry_after_e_repete():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"ok": False, "parameters": {"retry_after": 3}})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 5}})

    assert asyncio.run(_service(handler).send_photo("c", "p", "t")) == 5
    assert calls["n"] == 2


def test_timeout_de_leitura_nao_reenvia():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        raise httpx.ReadTimeout("lento", request=request)

    with pytest.raises(TelegramError) as exc:
        asyncio.run(_service(handler).send_photo("c", "p", "t"))
    assert calls["n"] == 1
    assert "SECRET" not in str(exc.value)


def test_falha_de_conexao_repete_e_nao_vaza_token():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        raise httpx.ConnectError("sem rede", request=request)

    with pytest.raises(TelegramError) as exc:
        asyncio.run(_service(handler).send_message("c", "t"))
    assert calls["n"] == 3
    assert "SECRET" not in str(exc.value)


def test_erro_da_api_vira_telegram_error():
    def handler(request):
        return httpx.Response(400, json={"ok": False, "description": "Bad Request: chat not found"})

    with pytest.raises(TelegramError, match="chat not found"):
        asyncio.run(_service(handler).send_photo("c", "p", "t"))


def _product(**kw):
    base = {"product_name": "Fone <Pro> & Cia", "score": 90, "price": 1234.5, "discount": 35.4, "rating": 4.76}
    return ProductOpportunity(**{**base, **kw})


def test_legenda_tem_preco_desconto_link_e_escapa_html():
    cap = build_post_caption(_product(), "Som potente 🎧", "https://s.shopee.com.br/x", is_promo=False)
    assert "<b>Fone &lt;Pro&gt; &amp; Cia</b>" in cap
    assert "R$ 1.234,50" in cap
    assert "35% de desconto" in cap
    assert "4.8/5" in cap
    assert cap.rstrip().endswith("https://s.shopee.com.br/x")
    assert "PROMOÇÃO" not in cap


def test_legenda_promocao_so_quando_regra_real():
    cap = build_post_caption(_product(), "Corre!", "https://s.shopee.com.br/x", is_promo=True)
    assert "PROMOÇÃO" in cap


def test_sanitize_copy_remove_links_precos_e_promocao():
    txt = "Promoção! Só R$ 9,90 com 50% off, veja https://x.com e www.y.com.br. Queda de preço!"
    out = sanitize_copy(txt, is_promo=False)
    for proibido in ("promo", "r$", "50%", "http", "www", "queda"):
        assert proibido not in out.lower()
    assert "Promoção" in sanitize_copy("Promoção boa", is_promo=True)


def test_legenda_longa_respeita_limite():
    cap = build_post_caption(_product(product_name="N" * 500), "c" * 2000, "https://s.shopee.com.br/x", False)
    assert len(cap) <= 1024
    assert "https://s.shopee.com.br/x" in cap
    assert "R$ 1.234,50" in cap


def test_format_brl():
    assert format_brl(49.9) == "R$ 49,90"
    assert format_brl(1000000) == "R$ 1.000.000,00"
