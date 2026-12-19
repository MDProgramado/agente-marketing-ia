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


class _FakeCompletions:
    def __init__(self, content=None, error=None):
        self.content, self.error, self.kwargs = content, error, None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        msg = type("M", (), {"content": self.content})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()


def _llm(completions):
    chat = type("Chat", (), {"completions": completions})()
    return type("Client", (), {"chat": chat})()


def test_caption_service_usa_llm_sem_dados_de_preco():
    from services.caption import CaptionService

    comp = _FakeCompletions(content="  Som que impressiona 🎧  ")
    out = asyncio.run(CaptionService(_llm(comp), "modelo-x").generate(_product()))
    assert out == "Som que impressiona 🎧"
    assert comp.kwargs["model"] == "modelo-x"
    prompt = comp.kwargs["messages"][-1]["content"]
    assert "1234" not in prompt and "35" not in prompt  # LLM não recebe preço nem desconto


def test_caption_service_fallback_quando_llm_falha():
    from services.caption import CaptionService

    comp = _FakeCompletions(error=RuntimeError("503"))
    out = asyncio.run(CaptionService(_llm(comp)).generate(_product()))
    assert out == CaptionService._fallback_copy("shopee") == "🔥 Achado na Shopee para conferir!"


def test_fallback_nao_cita_marketplace_errado():
    from models.offer import Offer
    from services.caption import CaptionService

    ml = Offer(source="mercadolivre", item_id="MLB1", title="Fone", image=None, link_product=None, price_now=1.0)
    out = asyncio.run(CaptionService(_llm(_FakeCompletions(error=RuntimeError("503")))).generate(ml))
    assert out == "🔥 Achado no Mercado Livre para conferir!"
    assert CaptionService._fallback_copy("outra") == "🔥 Achado para conferir!"
    vazio = asyncio.run(CaptionService(_llm(_FakeCompletions(content="   "))).generate(ml))
    assert vazio == "🔥 Achado no Mercado Livre para conferir!"


def test_legenda_modo_template_nao_chama_o_llm(monkeypatch):
    from config.settings import settings
    from models.offer import Offer
    from services.caption import CaptionService, build_offer_caption
    from services.whatsapp_format import format_offer_whatsapp

    monkeypatch.setattr(settings, "legenda_modo", "template")
    comp = _FakeCompletions(content="não devia aparecer")
    offer = Offer(source="shopee", item_id="1", title="Fone Bluetooth TWS", image="https://cdn/x.jpg",
                  link_product="https://shopee.com.br/p/1", price_now=89.9, discount_pct=40, rating=4.8)
    copy = asyncio.run(CaptionService(_llm(comp)).generate(offer))
    assert copy == "" and comp.kwargs is None  # o LLM não foi chamado
    caption = build_offer_caption(offer, copy, "https://s.shopee.com.br/x")
    assert caption.splitlines() == [
        "<b>Fone Bluetooth TWS</b>", "", "💰 R$ 89,90", "🏷️ 40% de desconto na Shopee", "⭐ 4.8/5", "",
        "👉 https://s.shopee.com.br/x",
    ]
    wa = format_offer_whatsapp(offer, copy, "https://s.shopee.com.br/x")
    assert "_" not in wa.splitlines()[1]  # sem linha de copy vazia no WhatsApp
