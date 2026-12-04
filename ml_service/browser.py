"""Navegação isolada no Chrome logado, sempre via CDP dentro do ml_service."""
from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections import deque
from typing import Any
from urllib.parse import urljoin

import httpx

from ml_service.parser import extrair_produtos
from ml_service.urls import e_url_ml, validar_url_lista, validar_url_produto


class CdpIndisponivel(RuntimeError):
    pass


class SessaoExpirada(RuntimeError):
    pass


class SemBotaoAfiliado(RuntimeError):
    pass


class Bloqueado(RuntimeError):
    pass


class TempoEsgotado(RuntimeError):
    pass


class LimiteExcedido(RuntimeError):
    pass


class UrlInvalida(ValueError):
    """URL de lista que não leva ao Mercado Livre (vira 400 url_invalida)."""


class _NuncaLevantada(Exception):
    """Placeholder dos erros do Playwright quando ele não está instalado (testes)."""


DOMINIOS_ML = ("mercadolivre.com.br", "mercadolivre.com", "mercadolibre.com.ar")
RECURSOS_BLOQUEADOS = frozenset({"image", "media", "font"})
TEMPO_BOTAO_SEGUNDOS = 15
MAX_REDIRECIONAMENTOS = 5


class Navegador:
    def __init__(
        self,
        cdp_url: str,
        playwright: Any,
        *,
        min_interval: float = 3.0,
        max_links_per_hour: int = 30,
        page_timeout_ms: int = 25000,
        transport: httpx.AsyncBaseTransport | None = None,
        erro_tempo: type[Exception] = _NuncaLevantada,
        erro_playwright: type[Exception] = _NuncaLevantada,
    ) -> None:
        self.cdp_url = cdp_url
        self._playwright = playwright
        self._min_interval = float(min_interval)
        self._max_links = int(max_links_per_hour)
        self._page_timeout_ms = int(page_timeout_ms)
        self._transport = transport
        # playwright.async_api.TimeoutError herda de playwright.async_api.Error,
        # não do TimeoutError embutido: precisa ser capturado explicitamente.
        self._erros_tempo: tuple[type[BaseException], ...] = (TimeoutError, asyncio.TimeoutError, erro_tempo)
        self._erro_playwright = erro_playwright
        self._lock = asyncio.Lock()
        # Separado do _lock: /health conecta sem esperar uma navegação em curso,
        # mas nunca duas coroutines iniciam driver/conexão ao mesmo tempo.
        self._lock_conexao = asyncio.Lock()
        self._driver: Any = None
        self._browser: Any = None
        self._ultimo_acesso: float | None = None
        self._links: deque[float] = deque()

    def _dominio_ml(self, dominio: str) -> bool:
        dominio = (dominio or "").lower().lstrip(".")
        return any(dominio == host or dominio.endswith("." + host) for host in DOMINIOS_ML)

    async def _parar_driver(self) -> None:
        driver, self._driver, self._browser = self._driver, None, None
        if driver is not None:
            with contextlib.suppress(Exception):
                await driver.stop()

    async def _conectar(self) -> Any:
        async with self._lock_conexao:
            if self._browser is not None and self._browser.is_connected():
                return self._browser
            try:
                if self._driver is None:
                    self._driver = await self._playwright().start()
                self._browser = await self._driver.chromium.connect_over_cdp(self.cdp_url)
            except Exception as exc:
                # Sem isto cada falha de conexão deixaria um processo do driver órfão.
                await self._parar_driver()
                raise CdpIndisponivel("CDP indisponível") from exc
            return self._browser

    async def fechar(self) -> None:
        """Encerra o driver do Playwright (no desligamento do serviço).

        Não chama ``browser.close()``: o Chrome é do systemd e deve continuar
        aberto e logado; parar o driver só desfaz a conexão CDP.
        """
        async with self._lock_conexao:
            await self._parar_driver()

    def _contexto(self, browser: Any) -> Any:
        contextos = getattr(browser, "contexts", None) or []
        if not contextos:
            raise CdpIndisponivel("contexto do Chrome indisponível")
        return contextos[0]

    async def _cookies_ml(self, contexto: Any) -> list[dict[str, Any]]:
        cookies = await contexto.cookies()
        return [c for c in cookies if self._dominio_ml(str(c.get("domain") or ""))]

    async def _esta_logado(self, contexto: Any) -> bool:
        return any(c.get("name") == "orguserid" for c in await self._cookies_ml(contexto))

    async def status(self) -> dict[str, bool]:
        try:
            browser = await self._conectar()
            contexto = self._contexto(browser)
            logado = await self._esta_logado(contexto)
        except (CdpIndisponivel, AttributeError, IndexError, TypeError, self._erro_playwright):
            return {"cdp": False, "logado": False}
        return {"cdp": True, "logado": logado}

    async def _aguardar_intervalo(self) -> None:
        if self._ultimo_acesso is not None:
            restante = self._min_interval - (time.monotonic() - self._ultimo_acesso)
            if restante > 0:
                await asyncio.sleep(restante)
        self._ultimo_acesso = time.monotonic()

    async def _preparar_aba(self, contexto: Any) -> Any:
        pagina = await contexto.new_page()
        await pagina.route("**/*", self._bloquear_recursos)
        return pagina

    async def _bloquear_recursos(self, route: Any) -> None:
        # O tipo do recurso fica no Request da rota (Route não tem resource_type).
        if route.request.resource_type in RECURSOS_BLOQUEADOS:
            await route.abort()
        else:
            await route.continue_()

    async def _fechar_aba(self, pagina: Any) -> None:
        # Fechar uma aba de conexão já caída não pode mascarar o erro original.
        with contextlib.suppress(self._erro_playwright):
            await pagina.close()

    def _falha_playwright(self, browser: Any, exc: BaseException, senao: Exception) -> Exception:
        """Erro do Playwright -> exceção do serviço (e o código da API).

        Timeout vira TempoEsgotado; conexão CDP caída vira CdpIndisponivel;
        o resto (net::ERR_*, elemento sumiu, aba fechada...) vira ``senao``.
        """
        if isinstance(exc, self._erros_tempo):
            return TempoEsgotado("tempo esgotado no navegador")
        if not browser.is_connected():
            return CdpIndisponivel("conexão CDP caiu durante a navegação")
        return senao

    async def _abrir(self, browser: Any, pagina: Any, url: str, mensagem: str) -> None:
        try:
            await pagina.goto(url, wait_until="domcontentloaded", timeout=self._page_timeout_ms)
        except self._erros_tempo as exc:
            raise TempoEsgotado(mensagem) from exc
        except self._erro_playwright as exc:  # net::ERR_*, aba/conexão fechada...
            raise self._falha_playwright(
                browser, exc, Bloqueado("falha ao carregar a página do Mercado Livre")
            ) from exc

    async def _user_agent(self, contexto: Any) -> str:
        paginas = getattr(contexto, "pages", None) or []
        if not paginas:
            return ""
        try:
            return str(await paginas[0].evaluate("navigator.userAgent") or "")
        except self._erro_playwright:
            return ""

    async def _buscar_http(self, contexto: Any, url: str) -> str:
        headers = {"Accept-Language": "pt-BR,pt;q=0.9"}
        user_agent = await self._user_agent(contexto)
        if user_agent:
            headers["User-Agent"] = user_agent
        kwargs: dict[str, Any] = {"timeout": 15.0, "headers": headers, "follow_redirects": True}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        async with httpx.AsyncClient(**kwargs) as cliente:
            for cookie in await self._cookies_ml(contexto):
                cliente.cookies.set(
                    str(cookie.get("name") or ""),
                    str(cookie.get("value") or ""),
                    domain=str(cookie.get("domain") or ""),
                    path=str(cookie.get("path") or "/"),
                )
            try:
                resposta = await cliente.get(url)
            except httpx.HTTPError:
                return ""
        if resposta.status_code != 200:
            return ""
        return resposta.text

    async def baixar(self, url: str) -> str:
        async with self._lock:
            await self._aguardar_intervalo()
            browser = await self._conectar()
            contexto = self._contexto(browser)
            html = await self._buscar_http(contexto, url)
            if html and extrair_produtos(html):
                return html

            pagina = await self._preparar_aba(contexto)
            try:
                await self._abrir(browser, pagina, url, "tempo esgotado ao abrir a página")
                html = await pagina.content()
            except self._erro_playwright as exc:  # content() com a aba ou a conexão caindo
                raise self._falha_playwright(
                    browser, exc, Bloqueado("falha ao ler a página do Mercado Livre")
                ) from exc
            finally:
                await self._fechar_aba(pagina)
            if not extrair_produtos(html):
                raise Bloqueado("Mercado Livre não entregou produtos")
            return html

    async def _resolver_encurtador(self, url: str) -> str:
        """Segue o bit.ly salto a salto pelo httpx (sem cookies) até uma URL do ML.

        O Chrome nunca abre o encurtador: senão ele seguiria o redirecionamento
        para qualquer host (até 127.0.0.1:9222, o próprio CDP) antes da checagem.
        Cada salto precisa ser https em bit.ly ou no ML.
        """
        kwargs: dict[str, Any] = {"timeout": 15.0, "follow_redirects": False}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        atual = url
        async with httpx.AsyncClient(**kwargs) as cliente:
            for _ in range(MAX_REDIRECIONAMENTOS + 1):
                try:
                    atual = validar_url_lista(atual)
                except ValueError as exc:
                    raise UrlInvalida("redirecionamento para fora do Mercado Livre") from exc
                if e_url_ml(atual):
                    return atual
                try:
                    resposta = await cliente.get(atual)
                except httpx.TimeoutException as exc:
                    raise TempoEsgotado("tempo esgotado no encurtador") from exc
                except httpx.HTTPError as exc:
                    raise Bloqueado("encurtador inacessível") from exc
                destino = resposta.headers.get("location")
                if not resposta.is_redirect or not destino:
                    raise UrlInvalida("encurtador não redirecionou para o Mercado Livre")
                atual = urljoin(atual, destino)
        raise UrlInvalida("redirecionamentos demais")

    async def abrir_lista(self, url: str) -> tuple[str, str]:
        """Lista de produtos (ex.: elegíveis a um cupom): (url_final, html) da 1ª página.

        UrlInvalida se o encurtador ou a aba terminarem fora do ML; nesse caso
        o conteúdo nem é lido. Bloqueado se a lista não tiver produtos.
        """
        url = validar_url_lista(url)
        async with self._lock:
            await self._aguardar_intervalo()
            destino = await self._resolver_encurtador(url)
            browser = await self._conectar()
            contexto = self._contexto(browser)
            pagina = await self._preparar_aba(contexto)
            try:
                await self._abrir(browser, pagina, destino, "tempo esgotado ao abrir a lista")
                url_final = str(pagina.url or "")
                if not e_url_ml(url_final):
                    raise UrlInvalida("a lista terminou fora do Mercado Livre")
                html = await pagina.content()
            except self._erro_playwright as exc:
                raise self._falha_playwright(
                    browser, exc, Bloqueado("falha ao ler a lista do Mercado Livre")
                ) from exc
            finally:
                await self._fechar_aba(pagina)
        if not extrair_produtos(html):
            raise Bloqueado("lista do Mercado Livre sem produtos")
        return url_final, html

    async def _limite_disponivel(self) -> None:
        agora = time.monotonic()
        while self._links and agora - self._links[0] >= 3600:
            self._links.popleft()
        if len(self._links) >= self._max_links:
            raise LimiteExcedido("limite de links por hora excedido")

    async def _valor_link(self, campo: Any) -> str:
        async def esperar() -> str:
            while True:
                valor = str(await campo.input_value()).strip()
                if re.match(r"^https://", valor):
                    return valor
                await asyncio.sleep(0.1)

        return await asyncio.wait_for(esperar(), TEMPO_BOTAO_SEGUNDOS)

    async def gerar_link(self, url: str) -> str:
        url = validar_url_produto(url)
        async with self._lock:
            await self._limite_disponivel()
            await self._aguardar_intervalo()
            browser = await self._conectar()
            contexto = self._contexto(browser)
            pagina = await self._preparar_aba(contexto)
            try:
                await self._abrir(browser, pagina, url, "tempo esgotado ao abrir o anúncio")

                botao = pagina.get_by_test_id("generate_link_button")
                try:
                    await botao.wait_for(state="visible", timeout=TEMPO_BOTAO_SEGUNDOS * 1000)
                except self._erros_tempo as exc:
                    if not await self._esta_logado(contexto):
                        raise SessaoExpirada("sessão expirada") from exc
                    raise SemBotaoAfiliado("botão de afiliado ausente") from exc
                await botao.click()

                campo = pagina.get_by_test_id("text-field__label_link")
                try:
                    link = await self._valor_link(campo)
                except self._erros_tempo as exc:
                    raise TempoEsgotado("tempo esgotado ao gerar o link") from exc
            except self._erro_playwright as exc:  # wait_for, click, input_value fora do timeout
                raise self._falha_playwright(
                    browser, exc, SemBotaoAfiliado("falha ao usar o botão de afiliado")
                ) from exc
            finally:
                await self._fechar_aba(pagina)
            self._links.append(time.monotonic())
            return link
