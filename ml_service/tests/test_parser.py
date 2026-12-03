from ml_service.parser import CAMPOS, extrair_produtos_html, extrair_produtos_json


def test_card_normal(card_base, montar_json):
    produtos = extrair_produtos_json(montar_json(card_base))

    assert produtos == [{
        "item_id": "MLB1234567890",
        "titulo": "Fone Bluetooth Teste",
        "url": (
            "https://www.mercadolivre.com.br/produto-teste/p/MLB99999999"
            "?pdp_filters=item_id%3AMLB1234567890"
        ),
        "preco": 89.9,
        "preco_anterior": 119.9,
        "desconto": 25,
        "nota": 4.8,
        "vendas": 500,
        "imagem": "https://http2.mlstatic.com/D_NQ_NP_123456-MLA123456789_112026-F.jpg",
        "patrocinado": False,
    }]
    assert set(produtos[0]) == set(CAMPOS)


def test_card_patrocinado(card_base, com_card, montar_json):
    produtos = extrair_produtos_json(montar_json(com_card(card_base, **{
        "polycard.metadata.is_pad": "true",
    })))

    assert produtos[0]["patrocinado"] is True


def test_card_sem_preco_anterior(card_base, com_card, montar_json):
    card = com_card(card_base)
    price = card["polycard"]["components"][1]["price"]
    price.pop("price_labels")
    price.pop("discount_pct")

    produtos = extrair_produtos_json(montar_json(card))

    assert produtos[0]["preco"] == 89.9
    assert produtos[0]["preco_anterior"] is None
    assert produtos[0]["desconto"] is None


def test_tokens_javascript_sao_descartados(card_base, com_card, montar_json):
    card = com_card(card_base, **{
        "polycard.metadata.signal.reviews_rating": '"__U__"',
        "polycard.metadata.signal.sales": '"__NAN__"',
        "polycard.metadata.url_fragments": '"__AT__"',
        "polycard.components.1.price.discount_pct": '"__DOLLAR__"',
    })
    html = montar_json(card, tokens={
        '"__U__"': "u",
        '"__NAN__"': "NaN",
        '"__AT__"': "@12",
        '"__DOLLAR__"': "$x",
    })

    produtos = extrair_produtos_json(html)

    assert len(produtos) == 1
    assert produtos[0]["nota"] is None
    assert produtos[0]["vendas"] is None
    assert produtos[0]["preco"] == 89.9
    assert produtos[0]["preco_anterior"] == 119.9
    assert produtos[0]["desconto"] == 25


def test_cards_invalidos_e_repetidos_sao_descartados(card_base, com_card, montar_json):
    sem_id = com_card(card_base, **{"polycard.metadata.id": "ABC123"})
    sem_titulo = com_card(card_base, **{"polycard.components.0.title.text": ""})
    sem_preco = com_card(card_base, **{"polycard.components.1.price.current_price.value": None})
    repetido = com_card(card_base)

    produtos = extrair_produtos_json(montar_json(sem_id, sem_titulo, sem_preco, card_base, repetido))

    assert [p["item_id"] for p in produtos] == ["MLB1234567890"]


def test_fallback_html(montar_html):
    produtos = extrair_produtos_html(montar_html())

    assert produtos == [{
        "item_id": "MLB9876543210",
        "titulo": "Fone HTML Teste",
        "url": "https://www.mercadolivre.com.br/fone-teste/p/MLB-9876543210",
        "preco": 89.9,
        "preco_anterior": 119.9,
        "desconto": 25,
        "nota": None,
        "vendas": None,
        "imagem": "https://http2.mlstatic.com/D_NQ_NP_654321-MLA987654321_112026-F.jpg",
        "patrocinado": False,
    }]


def test_fallback_html_sem_item_id_e_descartado():
    html = """
    <div class="poly-card">
      <a class="poly-component__title" href="https://www.mercadolivre.com.br/fone">Fone</a>
      <span class="andes-money-amount" aria-label="10 reais"></span>
    </div>
    """

    assert extrair_produtos_html(html) == []


def test_tokens_dentro_de_strings_sao_preservados(card_base, com_card, montar_json):
    card = com_card(card_base, **{
        "polycard.components.0.title.text": "Kit a,u,b [NaN] x,@1,y",
        "polycard.metadata.signal.sales": '"__U__"',
    })
    produtos = extrair_produtos_json(montar_json(card, tokens={'"__U__"': "u"}))

    assert len(produtos) == 1
    assert produtos[0]["titulo"] == "Kit a,u,b [NaN] x,@1,y"
    assert produtos[0]["vendas"] is None
