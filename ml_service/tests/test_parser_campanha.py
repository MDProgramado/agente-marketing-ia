"""Página de campanha do ML (link do cupom cai em /natal?...): cards em "polycards":[...].

HTML sintético com a mesma estrutura da página real (barras como \\u002F,
cards direto no array, sem nota nem vendas). Nenhuma página real salva.
"""
from __future__ import annotations

import json

from ml_service.parser import CAMPOS, extrair_produtos, extrair_produtos_campanha, extrair_produtos_html


def card(item_id="MLB4497208301", up="MLBU3820216226", titulo="Ar-condicionado LG Dual Inverter 24.000 Btu",
         atual=4294, anterior=5414.2, foto="942415-MLB107106197260_022026"):
    price = {"current_price": {"value": atual, "currency_id": "BRL"},
             "discount_polylabel": {"text": "20% OFF"}}
    if anterior is not None:
        price["price_labels"] = [{"values": [{"key": "previous_price", "price": {"value": anterior}}]}]
    return {
        "unique_id": f"u-{item_id}",
        "metadata": {
            "id": item_id,
            "user_product_id": up,
            "url": f"www.mercadolivre.com.br/ar-condicionado-lg/up/{up}",
            "url_fragments": "#polycard_client=site-merch-be&position=1",
            "url_params": f"?pdp_filters=item_id%3A{item_id}",
        },
        "pictures": {"pictures": [{"id": foto}]},
        "components": [
            {"type": "title", "id": "title", "title": {"text": titulo}},
            {"type": "price", "id": "price_v2", "price": price},
        ],
    }


def pagina(*cards, extra=""):
    contexto = {"picture_template": "https://http2.mlstatic.com/D_{square}_NP{2x}_{id}-{size}.webp"}
    dados = {"items": {"experiments": [], "result": {"polycard_context": contexto, "polycards": list(cards)}}}
    # Como na página real: "/" escapado como / dentro do JSON.
    serializado = json.dumps(dados, ensure_ascii=False).replace("/", "\\u002F")
    return f"<html><body>{extra}<script>window.__PRELOADED_STATE__ = {serializado};</script></body></html>"


def test_card_de_campanha_mapeado():
    [produto] = extrair_produtos(pagina(card()))
    assert produto == {
        "item_id": "MLB4497208301",
        "titulo": "Ar-condicionado LG Dual Inverter 24.000 Btu",
        "url": ("https://www.mercadolivre.com.br/ar-condicionado-lg/up/MLBU3820216226"
                "?pdp_filters=item_id%3AMLB4497208301"),
        "preco": 4294.0,
        "preco_anterior": 5414.2,
        "desconto": 20,
        "nota": None,
        "vendas": None,
        "imagem": "https://http2.mlstatic.com/D_NQ_NP_942415-MLB107106197260_022026-F.jpg",
        "patrocinado": False,
    }
    assert set(produto) == set(CAMPOS)


def test_varios_arrays_sem_repetir_item_e_card_invalido_ignorado():
    html = pagina(card(), card(item_id="MLB1", up="MLBU1"), {"metadata": {"id": "xyz"}})
    html += pagina(card(), card(item_id="MLB2", up="MLBU2", anterior=None))
    produtos = extrair_produtos_campanha(html)
    assert [p["item_id"] for p in produtos] == ["MLB4497208301", "MLB1", "MLB2"]
    assert produtos[2]["preco_anterior"] is None


def test_json_quebrado_nao_derruba():
    html = '<script>{"polycards":[{"metadata": </script>' + pagina(card())
    assert [p["item_id"] for p in extrair_produtos(html)] == ["MLB4497208301"]


def test_sem_duplicata_entre_os_formatos(card_base, montar_json):
    # Mesmo item na busca (_n.ctx) e na campanha: fica o da busca, uma vez só.
    busca = montar_json(card_base)
    item = card_base["polycard"]["metadata"]["id"]
    html = busca + pagina(card(item_id=item), card(item_id="MLB777"))
    produtos = extrair_produtos(html)
    assert [p["item_id"] for p in produtos] == [item, "MLB777"]
    assert produtos[0]["nota"] == 4.8  # veio da busca


def test_campanha_tem_prioridade_sobre_o_html():
    html_card = (
        '<div class="poly-card"><a class="poly-component__title" '
        'href="https://www.mercadolivre.com.br/x/p/MLB555">Outro</a>'
        '<div class="poly-price__current"><span class="andes-money-amount" '
        'aria-label="10 reais"></span></div></div>'
    )
    produtos = extrair_produtos(pagina(card(), extra=html_card))
    assert [p["item_id"] for p in produtos] == ["MLB4497208301"]


def test_fallback_html_troca_webp_por_jpg():
    html = (
        '<div class="poly-card"><img src="https://http2.mlstatic.com/D_Q_NP_2X_942415-MLB107106197260_022026-AB.webp">'
        '<a class="poly-component__title" href="https://www.mercadolivre.com.br/x/p/MLB555#pos=1">Produto</a>'
        '<div class="poly-price__current"><span class="andes-money-amount" aria-label="10 reais"></span></div></div>'
        '<div class="poly-card"><img src="https://http2.mlstatic.com/sem-id.webp">'
        '<a class="poly-component__title" href="https://www.mercadolivre.com.br/y/p/MLB556">Outro</a>'
        '<div class="poly-price__current"><span class="andes-money-amount" aria-label="12 reais"></span></div></div>'
    )
    produtos = extrair_produtos_html(html)
    assert produtos[0]["imagem"] == "https://http2.mlstatic.com/D_NQ_NP_942415-MLB107106197260_022026-F.jpg"
    assert produtos[1]["imagem"] == "https://http2.mlstatic.com/sem-id.webp"  # sem id: fica como veio
