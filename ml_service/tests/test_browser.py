import asyncio
from collections import deque
from functools import wraps
from types import SimpleNamespace

import httpx
import pytest
from ml_service.browser import (
    MAX_REDIRECIONAMENTOS,
    Bloqueado,
    CdpIndisponivel,
    LimiteExcedido,
    Navegador,
    SemBotaoAfiliado,
    SessaoExpirada,
    TempoEsgotado,
    UrlInvalida,
)

URL_PRODUTO = "https://www.mercadolivre.com.br/MLB1234567890-fone-teste"


def assincrono(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        return asyncio.run(func(*args, **kwargs))

    return wrapper


class FakeRoute:
    # Como no Playwright: o tipo do recurso fica em route.request, não na rota.
    def __init__(self, resource_type):
        self.request = SimpleNamespace(resource_type=resource_type)
        self.abortada = False
        self.continuada = False

    async def abort(self):
        self.abortada = True

    async def continue_(self):
        self.continuada = True


class FakeLocator:
    def __init__(self, visivel=True, valores=()):
        self.visivel = visivel
        self.valores = iter(valores)
        self.cliques = 0
        # Erro a levantar por método ("wait_for", "click", "input_value").
        self.erros = {}

    def _falhar(self, metodo):
        if metodo in self.erros:
            raise self.erros[metodo]

    async def wait_for(self, state, timeout=None):
        self._falhar("wait_for")
        if not self.visivel:
            raise asyncio.TimeoutError

    async def click(self):
        self._falhar("click")
        self.cliques += 1

    async def input_value(self):
        self._falhar("input_value")
        return next(self.valores, "")


class FakePagina:
    def __init__(self, html="", botao_visivel=True, valores=(), erro_goto=None):
        self.html = html
        self.erro_goto = erro_goto
        self.erro_content = None
        # page.url depois do goto: o destino simulado, ou a própria URL aberta.
        self.destino = None
        self.url = "about:blank"
        self.conteudos = 0
        self.gotos = []
        self.fechada = False
        self.avaliacoes = []
        self.rota = None
        self.botao = FakeLocator(botao_visivel)
        self.campo = FakeLocator(valores=valores)

    def get_by_test_id(self, identificador):
        return self.botao if identificador == "generate_link_button" else self.campo

    async def evaluate(self, expressao):
        self.avaliacoes.append(expressao)
        return "FakeChrome/1.0"

    async def route(self, padrao, manipulador):
        self.rota = (padrao, manipulador)

    async def goto(self, url, wait_until=None, timeout=None):
        self.gotos.append((url, wait_until))
        if self.erro_goto is not None:
            raise self.erro_goto
        self.url = self.destino or url

    async def content(self):
        self.conteudos += 1
        if self.erro_content is not None:
            raise self.erro_content
        return self.html

    async def close(self):
        self.fechada = True


class FakeContexto:
    def __init__(self, pagina, cookies=()):
        self.pages = [pagina]
        self._cookies = list(cookies)
        self.novas = []
        self._pagina = pagina

    async def cookies(self):
        return self._cookies

    async def new_page(self):
        self.novas.append(self._pagina)
        return self._pagina


class FakeBrowser:
    def __init__(self, contexto, conectado=True):
        self.contexts = [contexto]
        self._conectado = conectado

    def is_connected(self):
        return self._conectado


class FakeChromium:
    def __init__(self, browser, falha=False):
        self.browser = browser
        self.falha = falha
        self.conexoes = []

    async def connect_over_cdp(self, url):
        self.conexoes.append(url)
        await asyncio.sleep(0)  # cede o loop, como a conexão real
        if self.falha:
            raise OSError("cdp caiu")
        return self.browser


class FakePlaywright:
    def __init__(self, chromium):
        self.chromium = chromium
        self.inicios = 0
        self.paradas = 0

    async def start(self):
        self.inicios += 1
        return self

    async def stop(self):
        self.paradas += 1


def _transporte(html, status=200, captura=None):
    def manipulador(request):
        if captura is not None:
            captura.append(request)
        return httpx.Response(status, text=html)

    return httpx.MockTransport(manipulador)


def _montar(
    html,
    *,
    cookies=(),
    botao_visivel=True,
    valores=(),
    status_http=200,
    captura=None,
    falha_cdp=False,
    min_interval=0,
    max_links=30,
    erro_goto=None,
    **opcoes,
):
    pagina = FakePagina(html, botao_visivel, valores, erro_goto)
    contexto = FakeContexto(pagina, cookies)
    browser = FakeBrowser(contexto)
    chromium = FakeChromium(browser, falha_cdp)
    playwright = FakePlaywright(chromium)

    def fabrica():
        return playwright

    navegador = Navegador(
        "http://127.0.0.1:9222",
        fabrica,
        min_interval=min_interval,
        max_links_per_hour=max_links,
        transport=_transporte(html, status_http, captura),
        **opcoes,
    )
    return navegador, {
        "pagina": pagina,
        "contexto": contexto,
        "chromium": chromium,
        "playwright": playwright,
    }


def _cookie_logado():
    return {"name": "orguserid", "value": "123", "domain": "mercadolivre.com.br", "path": "/"}


@assincrono
async def test_status_logado(card_base, montar_json):
    navegador, objetos = _montar(montar_json(card_base), cookies=[_cookie_logado()])

    assert await navegador.status() == {"cdp": True, "logado": True}
    assert objetos["chromium"].conexoes == ["http://127.0.0.1:9222"]


@assincrono
async def test_status_sem_sessao(card_base, montar_json):
    navegador, _ = _montar(montar_json(card_base))

    assert await navegador.status() == {"cdp": True, "logado": False}


@assincrono
async def test_status_sem_cdp(card_base, montar_json, ):
    navegador, _ = _montar(montar_json(card_base), falha_cdp=True)

    assert await navegador.status() == {"cdp": False, "logado": False}


@assincrono
async def test_baixar_por_http_usa_cookies_e_user_agent(card_base, montar_json):
    html = montar_json(card_base)
    requisicoes = []
    navegador, objetos = _montar(html, cookies=[_cookie_logado()], captura=requisicoes)

    assert await navegador.baixar(URL_PRODUTO) == html
    assert not objetos["contexto"].novas
    assert requisicoes[0].headers["user-agent"] == "FakeChrome/1.0"
    assert "orguserid=123" in requisicoes[0].headers["cookie"]


@assincrono
async def test_baixar_fallback_bloqueia_recursos_e_fecha_aba(card_base, montar_json):
    html = montar_json(card_base)
    navegador, objetos = _montar(html, status_http=403)

    assert await navegador.baixar(URL_PRODUTO) == html
    pagina = objetos["pagina"]
    assert pagina.gotos == [(URL_PRODUTO, "domcontentloaded")]
    assert pagina.fechada
    padrao, manipulador = pagina.rota
    assert padrao == "**/*"
    for recurso in ("image", "media", "font"):
        rota = FakeRoute(recurso)
        await manipulador(rota)
        assert rota.abortada
    rota = FakeRoute("document")
    await manipulador(rota)
    assert rota.continuada


@assincrono
async def test_baixar_sem_produtos_nas_duas_tentativas():
    navegador, objetos = _montar("<html><body>bloqueado</body></html>")

    with pytest.raises(Bloqueado):
        await navegador.baixar(URL_PRODUTO)
    assert objetos["pagina"].fechada


@assincrono
async def test_baixar_sem_cdp(card_base, montar_json):
    navegador, _ = _montar(montar_json(card_base), falha_cdp=True)

    with pytest.raises(CdpIndisponivel):
        await navegador.baixar(URL_PRODUTO)


@assincrono
async def test_gerar_link_valida_url_antes_de_abrir_aba(card_base, montar_json):
    navegador, objetos = _montar(montar_json(card_base))

    with pytest.raises(ValueError, match="url_invalida"):
        await navegador.gerar_link("http://www.mercadolivre.com.br/MLB1234567890")
    assert not objetos["contexto"].novas
    assert not objetos["chromium"].conexoes


@assincrono
async def test_gerar_link(card_base, montar_json):
    navegador, objetos = _montar(
        montar_json(card_base),
        valores=("https://meli.la/abc123",),
        cookies=[_cookie_logado()],
    )

    assert await navegador.gerar_link(URL_PRODUTO) == "https://meli.la/abc123"
    assert objetos["pagina"].botao.cliques == 1
    assert objetos["pagina"].fechada


@assincrono
async def test_sessao_expirada(card_base, montar_json):
    navegador, objetos = _montar(montar_json(card_base), botao_visivel=False)

    with pytest.raises(SessaoExpirada):
        await navegador.gerar_link(URL_PRODUTO)
    assert objetos["pagina"].fechada


@assincrono
async def test_sem_botao_afiliado(card_base, montar_json):
    navegador, _ = _montar(montar_json(card_base), botao_visivel=False, cookies=[_cookie_logado()])

    with pytest.raises(SemBotaoAfiliado):
        await navegador.gerar_link(URL_PRODUTO)


@assincrono
async def test_tempo_esgotado_no_campo(card_base, montar_json, monkeypatch):
    monkeypatch.setattr("ml_service.browser.TEMPO_BOTAO_SEGUNDOS", 0.05)
    navegador, _ = _montar(montar_json(card_base))

    with pytest.raises(TempoEsgotado):
        await navegador.gerar_link(URL_PRODUTO)


@assincrono
async def test_limite_de_links_por_hora(card_base, montar_json):
    navegador, _ = _montar(
        montar_json(card_base),
        valores=("https://meli.la/abc", "https://meli.la/def"),
        max_links=1,
    )

    assert await navegador.gerar_link(URL_PRODUTO) == "https://meli.la/abc"
    with pytest.raises(LimiteExcedido):
        await navegador.gerar_link(URL_PRODUTO)


# --- correções da revisão ---------------------------------------------------


class ErroPlaywright(Exception):
    """Faz o papel de playwright.async_api.Error."""


class TimeoutPlaywright(ErroPlaywright):
    """Faz o papel de playwright.async_api.TimeoutError (herda de Error, não do embutido)."""


@assincrono
async def test_intervalo_minimo_entre_acessos(card_base, montar_json, monkeypatch):
    esperas = []

    async def sleep_falso(segundos):
        if segundos:  # sleep(0) dos fakes só cede o loop
            esperas.append(segundos)

    monkeypatch.setattr("ml_service.browser.asyncio.sleep", sleep_falso)
    navegador, _ = _montar(montar_json(card_base), min_interval=3)

    await navegador.baixar(URL_PRODUTO)
    await navegador.baixar(URL_PRODUTO)

    assert len(esperas) == 1 and 0 < esperas[0] <= 3


@assincrono
async def test_falha_de_cdp_para_o_driver_e_reconecta(card_base, montar_json):
    navegador, objetos = _montar(montar_json(card_base), falha_cdp=True)

    for _ in range(2):
        with pytest.raises(CdpIndisponivel):
            await navegador.baixar(URL_PRODUTO)
    assert objetos["playwright"].inicios == objetos["playwright"].paradas == 2

    objetos["chromium"].falha = False
    assert await navegador.status() == {"cdp": True, "logado": False}


@assincrono
async def test_status_e_baixar_simultaneos_iniciam_um_driver(card_base, montar_json):
    navegador, objetos = _montar(montar_json(card_base))

    await asyncio.gather(navegador.status(), navegador.baixar(URL_PRODUTO), navegador.status())

    assert objetos["playwright"].inicios == 1
    assert len(objetos["chromium"].conexoes) == 1


@assincrono
async def test_fechar_para_o_driver(card_base, montar_json):
    navegador, objetos = _montar(montar_json(card_base))
    await navegador.status()

    await navegador.fechar()
    await navegador.fechar()

    assert objetos["playwright"].paradas == 1


@assincrono
async def test_timeout_nativo_do_playwright_vira_tempo_esgotado():
    navegador, objetos = _montar(
        "", status_http=403, erro_goto=TimeoutPlaywright("Timeout 25000ms exceeded"),
        erro_tempo=TimeoutPlaywright, erro_playwright=ErroPlaywright,
    )

    with pytest.raises(TempoEsgotado):
        await navegador.baixar(URL_PRODUTO)
    assert objetos["pagina"].fechada


@pytest.mark.parametrize(("conectado", "esperada"), [(True, Bloqueado), (False, CdpIndisponivel)])
def test_erro_de_navegacao_do_playwright_tem_codigo(conectado, esperada):
    @assincrono
    async def cenario():
        navegador, objetos = _montar(
            "", status_http=403, erro_goto=ErroPlaywright("net::ERR_CONNECTION_RESET"),
            erro_tempo=TimeoutPlaywright, erro_playwright=ErroPlaywright,
        )
        await navegador.status()
        objetos["chromium"].browser._conectado = conectado

        with pytest.raises(esperada):
            await navegador.baixar(URL_PRODUTO)

    cenario()


# --- erros do Playwright fora do goto ---------------------------------------


def _montar_com_erros_playwright(html="", **opcoes):
    return _montar(html, erro_tempo=TimeoutPlaywright, erro_playwright=ErroPlaywright, **opcoes)


@pytest.mark.parametrize(("conectado", "esperada"), [(True, Bloqueado), (False, CdpIndisponivel)])
def test_erro_do_playwright_no_content_de_baixar(conectado, esperada):
    @assincrono
    async def cenario():
        navegador, objetos = _montar_com_erros_playwright(status_http=403)
        objetos["pagina"].erro_content = ErroPlaywright("Target page, context or browser has been closed")
        await navegador.status()
        objetos["chromium"].browser._conectado = conectado

        with pytest.raises(esperada):
            await navegador.baixar(URL_PRODUTO)
        assert objetos["pagina"].fechada

    cenario()


@pytest.mark.parametrize("metodo", ["wait_for", "click", "input_value"])
@pytest.mark.parametrize(("conectado", "esperada"), [(True, SemBotaoAfiliado), (False, CdpIndisponivel)])
def test_erro_do_playwright_em_gerar_link(metodo, conectado, esperada):
    @assincrono
    async def cenario():
        navegador, objetos = _montar_com_erros_playwright(
            cookies=[_cookie_logado()], valores=["https://meli.la/abc"]
        )
        localizador = objetos["pagina"].campo if metodo == "input_value" else objetos["pagina"].botao
        localizador.erros[metodo] = ErroPlaywright("Element is not attached to the DOM")
        await navegador.status()
        objetos["chromium"].browser._conectado = conectado

        with pytest.raises(esperada):
            await navegador.gerar_link(URL_PRODUTO)
        assert objetos["pagina"].fechada
        assert navegador._links == deque()  # falha não gasta o limite horário

    cenario()


@assincrono
async def test_timeout_do_playwright_no_click_vira_tempo_esgotado():
    navegador, objetos = _montar_com_erros_playwright(cookies=[_cookie_logado()])
    objetos["pagina"].botao.erros["click"] = TimeoutPlaywright("Timeout 30000ms exceeded")

    with pytest.raises(TempoEsgotado):
        await navegador.gerar_link(URL_PRODUTO)
    assert objetos["pagina"].fechada


@assincrono
async def test_sem_playwright_os_erros_nao_sao_engolidos():
    # Sem as classes reais injetadas, um erro qualquer não vira código da API.
    navegador, objetos = _montar("", status_http=403)
    objetos["pagina"].erro_content = RuntimeError("inesperado")

    with pytest.raises(RuntimeError):
        await navegador.baixar(URL_PRODUTO)


# --- abrir_lista (lista de produtos de um cupom) ----------------------------

BITLY = "https://bit.ly/4kOsYmy"
LISTA_ML = "https://lista.mercadolivre.com.br/_Container_cupom-tech"


def _montar_lista(html, redirecionamentos, *, destino=None, pagina_url=None):
    """Navegador com o httpx do encurtador simulado: {url: (status, location)}."""
    pedidos = []

    def manipulador(request):
        pedidos.append(str(request.url))
        status, location = redirecionamentos.get(str(request.url), (404, None))
        headers = {"location": location} if location else {}
        return httpx.Response(status, headers=headers)

    pagina = FakePagina(html)
    pagina.destino = pagina_url
    contexto = FakeContexto(pagina)
    chromium = FakeChromium(FakeBrowser(contexto))
    playwright = FakePlaywright(chromium)
    navegador = Navegador(
        "http://127.0.0.1:9222", lambda: playwright, min_interval=0,
        transport=httpx.MockTransport(manipulador),
    )
    return navegador, pagina, pedidos


@assincrono
async def test_lista_bitly_que_cai_no_ml_abre_so_o_ml_na_aba(card_base, montar_json):
    navegador, pagina, pedidos = _montar_lista(montar_json(card_base), {BITLY: (301, LISTA_ML)})

    url_final, html = await navegador.abrir_lista(BITLY)

    assert url_final == LISTA_ML
    assert "MLB1234567890" in html
    assert pedidos == [BITLY]  # o encurtador é resolvido pelo httpx...
    assert [g[0] for g in pagina.gotos] == [LISTA_ML]  # ...e o Chrome só abre o ML
    assert pagina.rota is not None  # mesmo bloqueio de image/media/font
    assert pagina.fechada


@assincrono
async def test_lista_redirecionamento_relativo_e_em_cadeia(card_base, montar_json):
    intermediario = "https://bit.ly/meio"
    navegador, pagina, _ = _montar_lista(
        montar_json(card_base), {BITLY: (302, "/meio"), intermediario: (301, LISTA_ML)}
    )
    url_final, _ = await navegador.abrir_lista(BITLY)
    assert url_final == LISTA_ML


@pytest.mark.parametrize(
    "location",
    ["https://evil.example/x", "http://lista.mercadolivre.com.br/x", "http://127.0.0.1:9222/json/version"],
)
def test_lista_bitly_que_cai_fora_do_ml_nao_abre_aba(location):
    @assincrono
    async def cenario():
        navegador, pagina, _ = _montar_lista("", {BITLY: (301, location)})
        with pytest.raises(UrlInvalida):
            await navegador.abrir_lista(BITLY)
        assert pagina.gotos == []

    cenario()


@pytest.mark.parametrize("status", [200, 404])
def test_lista_bitly_sem_redirecionamento_e_url_invalida(status):
    @assincrono
    async def cenario():
        navegador, pagina, _ = _montar_lista("", {BITLY: (status, None)})
        with pytest.raises(UrlInvalida):
            await navegador.abrir_lista(BITLY)
        assert pagina.gotos == []

    cenario()


@assincrono
async def test_lista_redirecionamentos_demais():
    cadeia = {f"https://bit.ly/{i}": (301, f"https://bit.ly/{i + 1}") for i in range(MAX_REDIRECIONAMENTOS + 2)}
    navegador, pagina, pedidos = _montar_lista("", cadeia)
    with pytest.raises(UrlInvalida):
        await navegador.abrir_lista("https://bit.ly/0")
    assert len(pedidos) == MAX_REDIRECIONAMENTOS + 1
    assert pagina.gotos == []


@assincrono
async def test_lista_aba_que_termina_fora_do_ml_nao_le_o_conteudo(card_base, montar_json):
    navegador, pagina, _ = _montar_lista(
        montar_json(card_base), {BITLY: (301, LISTA_ML)}, pagina_url="https://evil.example/fim"
    )
    with pytest.raises(UrlInvalida):
        await navegador.abrir_lista(BITLY)
    assert pagina.conteudos == 0
    assert pagina.fechada


@assincrono
async def test_lista_url_do_ml_direto_nao_usa_o_encurtador(card_base, montar_json):
    navegador, pagina, pedidos = _montar_lista(montar_json(card_base), {})
    url_final, _ = await navegador.abrir_lista(LISTA_ML)
    assert url_final == LISTA_ML and pedidos == []


@assincrono
async def test_lista_sem_produtos_e_bloqueado():
    navegador, pagina, _ = _montar_lista("<html>nada</html>", {BITLY: (301, LISTA_ML)})
    with pytest.raises(Bloqueado):
        await navegador.abrir_lista(BITLY)
    assert pagina.fechada


@assincrono
async def test_lista_host_nao_permitido_nem_resolve():
    navegador, pagina, pedidos = _montar_lista("", {})
    with pytest.raises(ValueError):
        await navegador.abrir_lista("https://tinyurl.com/abc")
    assert pedidos == [] and pagina.gotos == []


@assincrono
async def test_lista_erro_do_encurtador():
    def manipulador(request):
        raise httpx.ConnectError("caiu")

    navegador = Navegador("http://127.0.0.1:9222", lambda: None, min_interval=0,
                          transport=httpx.MockTransport(manipulador))
    with pytest.raises(Bloqueado):
        await navegador.abrir_lista(BITLY)
