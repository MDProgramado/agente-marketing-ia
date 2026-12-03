"""Navegação isolada no Chrome logado, sempre via CDP dentro do ml_service."""
from __future__ import annotations

import asyncio
import re
import time
from collections import deque
from typing import Any

import httpx

from ml_service.parser import extrair_produtos
from ml_service.urls import validar_url_produto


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


DOMINIOS_ML = ("mercadolivre.com.br", "mercadolivre.com", "mercadolibre.com.ar")
RECURSOS_BLOQUEADOS = frozenset({"image", "media", "font"})
TEMPO_BOTAO_SEGUNDOS = 15


class Navegador:
    def __init__(
        self,
        cdp_url: str,
        playwright: Any,
        *,
        min_interval: float = 3.0,
        max_links_per_hour: int = 30,
        page_timeout_ms: int = 25000,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.cdp_url = cdp_url
        self._playwright = playwright
        self._min_interval = float(min_interval)
        self._max_links = int(max_links_per_hour)
        self._page_timeout_ms = int(page_timeout_ms)
        self._transport = transport
        self._lock = asyncio.Lock()
        self._driver: Any = None
        self._browser: Any = None
        self._ultimo_acesso: float | None = None
        self._links: deque[float] = deque()

    def _dominio_ml(self, dominio: str) -> bool:
        dominio = (dominio or "").lower().lstrip(".")
        return any(dominio == host or dominio.endswith("." + host) for host in DOMINIOS_ML)

    async def _conectar(self) -> Any:
        if self._browser is not None and self._browser.is_connected():
            return self._browser
        try:
            if self._driver is None:
                self._driver = await self._playwright().start()
            self._browser = await self._driver.chromium.connect_over_cdp(self.cdp_url)
        except Exception as exc:
            self._driver = None
            self._browser = None
            raise CdpIndisponivel("CDP indisponível") from exc
        return self._browser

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
        except (CdpIndisponivel, AttributeError, IndexError, TypeError):
            return {"cdp": False, "logado": False}
        return {"cdp": True, "logado": logado}

    async def _aguardar_intervalo(self) -> None:
        if self._ultimo_acesso is None:
            return
        restante = self._min_interval - (time.monotonic() - self._ultimo_acesso)
        if restante > 0:
            await asyncio.sleep(restante)
        self._ultimo_acesso = time.monotonic()

    async def _preparar_aba(self, contexto: Any) -> Any:
        pagina = await contexto.new_page()
        await pagina.route("**/*", self._bloquear_recursos)
        return pagina

    async def _bloquear_recursos(self, route: Any) -> None:
        if getattr(route, "resource_type", None) in RECURSOS_BLOQUEADOS:
            await route.abort()
        else:
            await route.continue_()

    async def _buscar_http(self, contexto: Any, url: str) -> str:
        paginas = getattr(contexto, "pages", None) or []
        user_agent = await paginas[0].evaluate("navigator.userAgent") if paginas else ""
        headers = {"Accept-Language": "pt-BR,pt;q=0.9"}
        if user_agent:
            headers["User-Agent"] = str(user_agent)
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
                try:
                    await asyncio.wait_for(
                        pagina.goto(url, wait_until="domcontentloaded"),
                        self._page_timeout_ms / 1000,
                    )
                except (TimeoutError, asyncio.TimeoutError) as exc:
                    raise TempoEsgotado("tempo esgotado ao abrir a página") from exc
                html = await pagina.content()
            finally:
                await pagina.close()
            if not extrair_produtos(html):
                raise Bloqueado("Mercado Livre não entregou produtos")
            return html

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
                try:
                    await asyncio.wait_for(
                        pagina.goto(url, wait_until="domcontentloaded"),
                        self._page_timeout_ms / 1000,
                    )
                except (TimeoutError, asyncio.TimeoutError) as exc:
                    raise TempoEsgotado("tempo esgotado ao abrir o anúncio") from exc

                botao = pagina.get_by_test_id("generate_link_button")
                try:
                    await asyncio.wait_for(
                        botao.wait_for(state="visible"),
                        TEMPO_BOTAO_SEGUNDOS,
                    )
                except (TimeoutError, asyncio.TimeoutError) as exc:
                    if not await self._esta_logado(contexto):
                        raise SessaoExpirada("sessão expirada") from exc
                    raise SemBotaoAfiliado("botão de afiliado ausente") from exc
                await botao.click()

                campo = pagina.get_by_test_id("text-field__label_link")
                try:
                    link = await self._valor_link(campo)
                except (TimeoutError, asyncio.TimeoutError) as exc:
                    raise TempoEsgotado("tempo esgotado ao gerar o link") from exc
            finally:
                await pagina.close()
            self._links.append(time.monotonic())
            return link
