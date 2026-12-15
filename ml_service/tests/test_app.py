import ml_service.app as modulo_app
import pytest
from fastapi.testclient import TestClient
from ml_service.app import criar_app
from ml_service.browser import (
    Bloqueado,
    CdpIndisponivel,
    LimiteExcedido,
    SemBotaoAfiliado,
    SessaoExpirada,
    TempoEsgotado,
    UrlInvalida,
)
from ml_service.config import Config, carregar_config

# Baixa entropia de propósito: o gitleaks do CI não confunde com segredo real.
TOKEN = "x" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}
URL_PRODUTO = "https://www.mercadolivre.com.br/fone-teste/p/MLB1234567890"


class FakeNavegador:
    def __init__(self, paginas=None, link="https://meli.la/abc", status=None, erro=None):
        self.paginas = list(paginas or [""])
        self.link = link
        self._status = status or {"cdp": True, "logado": True}
        self.erro = erro
        self.baixadas = []
        self.gerados = []
        self.url_final = "https://lista.mercadolivre.com.br/_Container_cupom-tech"

    async def status(self):
        return self._status

    async def baixar(self, url):
        if self.erro:
            raise self.erro
        self.baixadas.append(url)
        return self.paginas[min(len(self.baixadas), len(self.paginas)) - 1]

    async def gerar_link(self, url):
        if self.erro:
            raise self.erro
        self.gerados.append(url)
        return self.link

    async def abrir_lista(self, url):
        if self.erro:
            raise self.erro
        self.baixadas.append(url)
        return self.url_final, self.paginas[0]


def config_teste(**alteracoes):
    valores = {
        "token": TOKEN,
        "cdp_url": "http://127.0.0.1:9222",
        "min_interval_seconds": 0,
        "max_links_per_hour": 30,
        "page_timeout_ms": 25000,
    }
    valores.update(alteracoes)
    return Config(**valores)


def cliente_com(navegador):
    return TestClient(criar_app(config_teste(), lambda: navegador))


# --- autenticação ---------------------------------------------------------


@pytest.mark.parametrize(
    "cabecalhos",
    [
        {},
        {"Authorization": "Bearer errado"},
        {"Authorization": TOKEN},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": f"Bearer {TOKEN}x"},
    ],
)
def test_token_ausente_ou_errado_retorna_401(cabecalhos):
    cliente = cliente_com(FakeNavegador())
    for metodo, rota in (("get", "/health"), ("get", "/ofertas"), ("post", "/link")):
        resposta = cliente.request(metodo, rota, headers=cabecalhos, json={"url": URL_PRODUTO})
        assert resposta.status_code == 401
        assert resposta.json() == {"erro": "nao_autorizado"}


def test_sem_token_e_parametro_invalido_retorna_401_antes_do_400():
    navegador = FakeNavegador()
    cliente = cliente_com(navegador)
    assert cliente.get("/ofertas?paginas=99&limite=abc").status_code == 401
    resposta = cliente.post("/link", json={"sem_url": 1})
    assert resposta.status_code == 401
    assert resposta.json() == {"erro": "nao_autorizado"}
    assert navegador.baixadas == [] and navegador.gerados == []


# --- /health --------------------------------------------------------------


def test_health_ok():
    cliente = cliente_com(FakeNavegador(status={"cdp": True, "logado": False}))
    resposta = cliente.get("/health", headers=AUTH)
    assert resposta.status_code == 200
    assert resposta.json() == {"cdp": True, "logado": False}


def test_navegador_unico_entre_requisicoes():
    criados = []

    def fabrica():
        criados.append(FakeNavegador())
        return criados[-1]

    cliente = TestClient(criar_app(config_teste(), fabrica))
    for _ in range(3):
        assert cliente.get("/health", headers=AUTH).status_code == 200
    assert len(criados) == 1


# --- /ofertas -------------------------------------------------------------


def test_ofertas_por_termo(card_base, montar_json):
    navegador = FakeNavegador([montar_json(card_base)])
    resposta = cliente_com(navegador).get("/ofertas?termo=fone sem fio", headers=AUTH)
    assert resposta.status_code == 200
    ofertas = resposta.json()["ofertas"]
    assert len(ofertas) == 1
    assert set(ofertas[0]) == {
        "item_id", "titulo", "url", "preco", "preco_anterior", "desconto",
        "nota", "vendas", "imagem", "patrocinado",
    }
    assert ofertas[0]["item_id"] == "MLB1234567890"
    assert navegador.baixadas == ["https://lista.mercadolivre.com.br/fone-sem-fio"]


def test_ofertas_termo_acentuado_busca_sem_acento(card_base, montar_json):
    navegador = FakeNavegador([montar_json(card_base)])
    resposta = cliente_com(navegador).get("/ofertas?termo=comedouro automático", headers=AUTH)
    assert resposta.status_code == 200
    assert navegador.baixadas == ["https://lista.mercadolivre.com.br/comedouro-automatico"]


def test_ofertas_por_tipo_e_categoria(card_base, montar_json):
    navegador = FakeNavegador([montar_json(card_base)])
    resposta = cliente_com(navegador).get("/ofertas?tipo=relampago&categoria=games", headers=AUTH)
    assert resposta.status_code == 200
    assert "promotion_type=lightning" in navegador.baixadas[0]
    assert "category=MLB1144" in navegador.baixadas[0]


def test_ofertas_da_categoria_so_do_full(card_base, montar_json):
    navegador = FakeNavegador([montar_json(card_base)])
    resposta = cliente_com(navegador).get("/ofertas?categoria=MLB1071&full=true", headers=AUTH)
    assert resposta.status_code == 200
    assert navegador.baixadas == ["https://www.mercadolivre.com.br/ofertas?category=MLB1071&shipping=fulfillment"]


def test_ofertas_descarta_patrocinadas_e_duplicadas_entre_paginas(card_base, com_card, montar_json):
    patrocinado = com_card(card_base, **{"polycard.metadata.id": "MLB555", "polycard.metadata.is_pad": "true"})
    outro = com_card(card_base, **{"polycard.metadata.id": "MLB777"})
    navegador = FakeNavegador([montar_json(card_base, patrocinado), montar_json(card_base, outro)])
    resposta = cliente_com(navegador).get("/ofertas?termo=fone&paginas=2", headers=AUTH)
    ids = [o["item_id"] for o in resposta.json()["ofertas"]]
    assert ids == ["MLB1234567890", "MLB777"]
    assert len(navegador.baixadas) == 2


def test_ofertas_respeita_limite_sem_baixar_paginas_extras(card_base, com_card, montar_json):
    outro = com_card(card_base, **{"polycard.metadata.id": "MLB777"})
    navegador = FakeNavegador([montar_json(card_base, outro)])
    resposta = cliente_com(navegador).get("/ofertas?termo=fone&paginas=3&limite=1", headers=AUTH)
    assert len(resposta.json()["ofertas"]) == 1
    assert len(navegador.baixadas) == 1


@pytest.mark.parametrize(
    "query",
    [
        "paginas=0",
        "paginas=4",
        "limite=0",
        "limite=101",
        "limite=abc",
        "tipo=outro",
        "termo=",
        "termo=%20%20",
        "termo=%21%40%23%24",  # só símbolos: "!@#$" não vira slug
        "termo=%C2%A8%C2%B4",  # "¨´": só acentos soltos
        "termo=" + "a" * 101,
        "categoria=categoria-que-nao-existe",
    ],
)
def test_ofertas_parametros_invalidos(query):
    navegador = FakeNavegador()
    resposta = cliente_com(navegador).get(f"/ofertas?{query}", headers=AUTH)
    assert resposta.status_code == 400
    assert resposta.json() == {"erro": "parametros_invalidos"}
    assert navegador.baixadas == []


# --- /link ----------------------------------------------------------------


def test_link_ok_remove_fragmento():
    navegador = FakeNavegador(link="https://meli.la/ok")
    resposta = cliente_com(navegador).post("/link", json={"url": URL_PRODUTO + "#polycard"}, headers=AUTH)
    assert resposta.status_code == 200
    assert resposta.json() == {"link": "https://meli.la/ok"}
    assert navegador.gerados == [URL_PRODUTO]


@pytest.mark.parametrize(
    "url",
    [
        "http://www.mercadolivre.com.br/MLB123",
        "https://evil.example/MLB123",
        "https://www.mercadolivre.com.br/sem-id",
        "https://meli.la/abc",
    ],
)
def test_link_url_invalida(url):
    navegador = FakeNavegador()
    resposta = cliente_com(navegador).post("/link", json={"url": url}, headers=AUTH)
    assert resposta.status_code == 400
    assert resposta.json() == {"erro": "url_invalida"}
    assert navegador.gerados == []


def test_link_corpo_invalido():
    resposta = cliente_com(FakeNavegador()).post("/link", json={"endereco": URL_PRODUTO}, headers=AUTH)
    assert resposta.status_code == 400
    assert resposta.json() == {"erro": "parametros_invalidos"}


# --- erros do navegador ---------------------------------------------------


ERROS = [
    (LimiteExcedido("x"), 429, "limite_excedido"),
    (Bloqueado("x"), 502, "bloqueado"),
    (SemBotaoAfiliado("x"), 502, "sem_botao_afiliado"),
    (CdpIndisponivel("x"), 503, "cdp_indisponivel"),
    (SessaoExpirada("x"), 503, "sessao_expirada"),
    (TempoEsgotado("x"), 504, "tempo_esgotado"),
]


@pytest.mark.parametrize(("erro", "status", "codigo"), ERROS)
def test_erros_do_navegador_no_link(erro, status, codigo):
    resposta = cliente_com(FakeNavegador(erro=erro)).post("/link", json={"url": URL_PRODUTO}, headers=AUTH)
    assert resposta.status_code == status
    assert resposta.json() == {"erro": codigo}


@pytest.mark.parametrize(("erro", "status", "codigo"), ERROS)
def test_erros_do_navegador_nas_ofertas(erro, status, codigo):
    resposta = cliente_com(FakeNavegador(erro=erro)).get("/ofertas?termo=fone", headers=AUTH)
    assert resposta.status_code == status
    assert resposta.json() == {"erro": codigo}


# --- config e app do módulo -----------------------------------------------


def test_config_exige_token_longo(monkeypatch):
    monkeypatch.setenv("ML_SERVICE_TOKEN", "x" * 31)
    with pytest.raises(RuntimeError, match="ML_SERVICE_TOKEN"):
        carregar_config()
    monkeypatch.delenv("ML_SERVICE_TOKEN")
    with pytest.raises(RuntimeError, match="ML_SERVICE_TOKEN"):
        carregar_config()


@pytest.mark.parametrize(
    ("variavel", "valor"),
    [
        ("ML_MIN_INTERVAL_SECONDS", "abc"),
        ("ML_MIN_INTERVAL_SECONDS", "-1"),
        ("ML_MAX_LINKS_PER_HOUR", "0"),
        ("ML_PAGE_TIMEOUT_MS", "rapido"),
    ],
)
def test_config_rejeita_numeros_invalidos(monkeypatch, variavel, valor):
    monkeypatch.setenv("ML_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv(variavel, valor)
    with pytest.raises(RuntimeError, match=variavel):
        carregar_config()


def test_config_padroes(monkeypatch):
    monkeypatch.setenv("ML_SERVICE_TOKEN", TOKEN)
    for nome in ("CDP_URL", "ML_MIN_INTERVAL_SECONDS", "ML_MAX_LINKS_PER_HOUR", "ML_PAGE_TIMEOUT_MS"):
        monkeypatch.delenv(nome, raising=False)
    assert carregar_config() == config_teste(min_interval_seconds=3.0)


def test_app_do_modulo_criado_sob_demanda(monkeypatch):
    monkeypatch.setenv("ML_SERVICE_TOKEN", TOKEN)
    monkeypatch.setattr(modulo_app, "_app", None)
    app = modulo_app.app
    assert app is modulo_app.app
    resposta = TestClient(app).get("/health")
    assert resposta.status_code == 401
    with pytest.raises(AttributeError):
        _ = modulo_app.nao_existe


# --- correções da revisão ---------------------------------------------------


def test_json_malformado_sem_token_retorna_401_e_com_token_400():
    # O FastAPI rejeita JSON malformado ao ler o corpo, antes das dependências.
    cliente = cliente_com(FakeNavegador())
    cabecalho_json = {"Content-Type": "application/json"}

    resposta = cliente.post("/link", content=b"{nao-e-json", headers=cabecalho_json)
    assert resposta.status_code == 401
    assert resposta.json() == {"erro": "nao_autorizado"}

    resposta = cliente.post("/link", content=b"{nao-e-json", headers={**cabecalho_json, **AUTH})
    assert resposta.status_code == 400
    assert resposta.json() == {"erro": "parametros_invalidos"}


class NavegadorComPaginaVazia(FakeNavegador):
    async def baixar(self, url):
        self.baixadas.append(url)
        if len(self.baixadas) > 1:
            raise Bloqueado("página sem produtos")
        return self.paginas[0]


def test_ofertas_pagina_seguinte_vazia_devolve_o_que_ja_veio(card_base, montar_json):
    navegador = NavegadorComPaginaVazia(paginas=[montar_json(card_base)])
    resposta = cliente_com(navegador).get("/ofertas?termo=fone&paginas=3", headers=AUTH)
    assert resposta.status_code == 200
    assert [o["item_id"] for o in resposta.json()["ofertas"]] == ["MLB1234567890"]
    assert len(navegador.baixadas) == 2


def test_ofertas_categoria_vazia_apos_normalizar_e_invalida():
    navegador = FakeNavegador()
    resposta = cliente_com(navegador).get("/ofertas?categoria=!!!", headers=AUTH)
    assert resposta.status_code == 400
    assert navegador.baixadas == []


def test_lifespan_fecha_o_navegador():
    class NavegadorFechavel(FakeNavegador):
        fechado = 0

        async def fechar(self):
            self.fechado += 1

    navegador = NavegadorFechavel()
    with TestClient(criar_app(config_teste(), lambda: navegador)) as cliente:
        assert cliente.get("/health", headers=AUTH).status_code == 200
    assert navegador.fechado == 1


# --- /lista -----------------------------------------------------------------

BITLY = "https://bit.ly/4kOsYmy"


def test_lista_bitly_que_cai_no_ml(card_base, com_card, montar_json):
    patrocinado = com_card(card_base, **{"polycard.metadata.id": "MLB555", "polycard.metadata.is_pad": "true"})
    outro = com_card(card_base, **{"polycard.metadata.id": "MLB777"})
    navegador = FakeNavegador([montar_json(card_base, patrocinado, outro)])
    resposta = cliente_com(navegador).get(f"/lista?url={BITLY}&limite=1", headers=AUTH)
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["url_final"] == navegador.url_final
    assert [o["item_id"] for o in dados["ofertas"]] == ["MLB1234567890"]
    assert navegador.baixadas == [BITLY]


def test_lista_sem_limite_devolve_todas_menos_patrocinadas(card_base, com_card, montar_json):
    patrocinado = com_card(card_base, **{"polycard.metadata.id": "MLB555", "polycard.metadata.is_pad": "true"})
    outro = com_card(card_base, **{"polycard.metadata.id": "MLB777"})
    navegador = FakeNavegador([montar_json(card_base, patrocinado, outro)])
    resposta = cliente_com(navegador).get(f"/lista?url={BITLY}", headers=AUTH)
    assert [o["item_id"] for o in resposta.json()["ofertas"]] == ["MLB1234567890", "MLB777"]


def test_lista_bitly_que_cai_fora_do_ml_e_400():
    navegador = FakeNavegador(erro=UrlInvalida("a lista terminou fora do Mercado Livre"))
    resposta = cliente_com(navegador).get(f"/lista?url={BITLY}", headers=AUTH)
    assert resposta.status_code == 400
    assert resposta.json() == {"erro": "url_invalida"}


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/lista",
        "http://bit.ly/4kOsYmy",
        "https://bit.ly.evil.example/x",
        "https://tinyurl.com/abc",
        "https://user@bit.ly/x",
        "https://bit.ly:8443/x",
        "https://mercadolivre.com.br.evil.example/x",
    ],
)
def test_lista_host_nao_permitido_e_400_sem_abrir(url):
    navegador = FakeNavegador()
    resposta = cliente_com(navegador).get("/lista", params={"url": url}, headers=AUTH)
    assert resposta.status_code == 400
    assert resposta.json() == {"erro": "url_invalida"}
    assert navegador.baixadas == []


def test_lista_sem_produtos_e_502():
    resposta = cliente_com(FakeNavegador(erro=Bloqueado("sem produtos"))).get(f"/lista?url={BITLY}", headers=AUTH)
    assert resposta.status_code == 502
    assert resposta.json() == {"erro": "bloqueado"}


@pytest.mark.parametrize("query", ["", "?url=", f"?url={BITLY}&limite=0", f"?url={BITLY}&limite=101"])
def test_lista_parametros_invalidos(query):
    navegador = FakeNavegador()
    resposta = cliente_com(navegador).get(f"/lista{query}", headers=AUTH)
    assert resposta.status_code == 400
    assert navegador.baixadas == []


def test_lista_sem_token_e_401():
    navegador = FakeNavegador()
    assert cliente_com(navegador).get(f"/lista?url={BITLY}").status_code == 401
    assert navegador.baixadas == []
