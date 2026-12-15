import pytest
from ml_service.urls import url_busca, url_ofertas, validar_url_produto


def test_url_busca():
    assert url_busca("fone bluetooth", 1) == "https://lista.mercadolivre.com.br/fone-bluetooth"
    assert url_busca("fone bluetooth", 3) == (
        "https://lista.mercadolivre.com.br/fone-bluetooth_Desde_101_NoIndex_True"
    )
    assert url_busca("café", 2) == "https://lista.mercadolivre.com.br/cafe_Desde_51_NoIndex_True"


@pytest.mark.parametrize(
    ("termo", "slug"),
    [
        ("comedouro automático", "comedouro-automatico"),
        ("Fone  Bluetooth!", "fone-bluetooth"),
        ("ção ÇÃO", "cao-cao"),
        ("  --Smart TV 50\"--  ", "smart-tv-50"),
    ],
)
def test_url_busca_slug_sem_acento_nem_simbolos(termo, slug):
    url = url_busca(termo)
    assert url == f"https://lista.mercadolivre.com.br/{slug}"
    assert "%" not in url  # quote não tem mais o que codificar


def test_url_busca_paginacao_mantem_o_slug():
    assert url_busca("comedouro automático", 2) == (
        "https://lista.mercadolivre.com.br/comedouro-automatico_Desde_51_NoIndex_True"
    )
    assert url_busca("comedouro automático", 3) == (
        "https://lista.mercadolivre.com.br/comedouro-automatico_Desde_101_NoIndex_True"
    )


@pytest.mark.parametrize("termo", ["", "   ", "!!!", "-- ? --", "§¨´"])
def test_url_busca_termo_sem_letras_nem_numeros_e_value_error(termo):
    with pytest.raises(ValueError):
        url_busca(termo)


def test_url_ofertas():
    assert url_ofertas() == "https://www.mercadolivre.com.br/ofertas"
    assert url_ofertas("relampago", pagina=2) == (
        "https://www.mercadolivre.com.br/ofertas?container_id=MLB1599405-1"
        "&promotion_type=lightning&page=2"
    )
    assert url_ofertas("todas", "informática") == (
        "https://www.mercadolivre.com.br/ofertas?category=MLB1648"
    )
    assert url_ofertas("imbativeis", "MLB1298579") == (
        "https://www.mercadolivre.com.br/ofertas?container_id=MLB1298579-1&deal_ids=MLB1298579"
        "&category=MLB1298579"
    )


def test_url_ofertas_full_por_id_de_categoria():
    assert url_ofertas("todas", "MLB264586", full=True) == (
        "https://www.mercadolivre.com.br/ofertas?category=MLB264586&shipping=fulfillment"
    )
    assert url_ofertas("todas", "MLB1648", pagina=2, full=True) == (
        "https://www.mercadolivre.com.br/ofertas?category=MLB1648&shipping=fulfillment&page=2"
    )


def test_validar_url_produto_valida():
    url = (
        "https://produto.mercadolivre.com.br/MLB-1234567890-fone-teste"
        "?pdp_filters=item_id%3AMLB1234567890#polycard_client=search"
    )
    assert validar_url_produto(url) == (
        "https://produto.mercadolivre.com.br/MLB-1234567890-fone-teste"
        "?pdp_filters=item_id%3AMLB1234567890"
    )


@pytest.mark.parametrize("url", [
    "http://www.mercadolivre.com.br/MLB1234567890",
    "https://www.mercadolivre.com.br/fone",
    "https://mercadolivre.com.br.evil.test/MLB1234567890",
    "https://user:pass@www.mercadolivre.com.br/MLB1234567890",
    "https://www.mercadolivre.com.br:8443/MLB1234567890",
    "https://www.mercadolivre.com.br/MLB1234 567890",
    "https://www.mercadolivre.com.br\\MLB1234567890",
    "https://www.mercadolivre.com.br:abc/MLB1234567890",
])
def test_validar_url_produto_recusa(url):
    with pytest.raises(ValueError, match="url_invalida"):
        validar_url_produto(url)


def test_resolver_categoria_nao_casa_texto_vazio_ou_curto():
    from ml_service.urls import resolver_categoria

    assert resolver_categoria("!!!") is None
    assert resolver_categoria("a") is None
    assert resolver_categoria("informatica") == "MLB1648"
    assert resolver_categoria("eletrodom") == "MLB5726"
