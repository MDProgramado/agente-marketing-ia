"""API HTTP do serviço de descoberta e links do Mercado Livre.

Rodar com: uvicorn ml_service.app:app (na VPS: ml_service/deploy/ml-service.service)
"""
from __future__ import annotations

import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ml_service.browser import (
    Bloqueado,
    CdpIndisponivel,
    LimiteExcedido,
    Navegador,
    SemBotaoAfiliado,
    SessaoExpirada,
    TempoEsgotado,
    UrlInvalida,
)
from ml_service.config import Config, carregar_config
from ml_service.parser import extrair_produtos
from ml_service.urls import (
    resolver_categoria,
    slug_busca,
    url_busca,
    url_ofertas,
    validar_url_lista,
    validar_url_produto,
)

# Exceção do navegador -> (status HTTP, código no corpo {"erro": ...}).
ERROS_NAVEGADOR: dict[type[Exception], tuple[int, str]] = {
    LimiteExcedido: (429, "limite_excedido"),
    Bloqueado: (502, "bloqueado"),
    SemBotaoAfiliado: (502, "sem_botao_afiliado"),
    CdpIndisponivel: (503, "cdp_indisponivel"),
    SessaoExpirada: (503, "sessao_expirada"),
    TempoEsgotado: (504, "tempo_esgotado"),
    UrlInvalida: (400, "url_invalida"),
}


class LinkRequest(BaseModel):
    url: str


class ErroApi(Exception):
    def __init__(self, status: int, codigo: str) -> None:
        super().__init__(codigo)
        self.status = status
        self.codigo = codigo


def _erro(status: int, codigo: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"erro": codigo})


def _navegador_real(configuracao: Config) -> Navegador:
    # Importado aqui: os testes (e o CI) rodam sem Playwright instalado.
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError
    from playwright.async_api import async_playwright

    return Navegador(
        configuracao.cdp_url,
        async_playwright,
        min_interval=configuracao.min_interval_seconds,
        max_links_per_hour=configuracao.max_links_per_hour,
        page_timeout_ms=configuracao.page_timeout_ms,
        erro_tempo=PlaywrightTimeoutError,
        erro_playwright=PlaywrightError,
    )


def criar_app(
    configuracao: Config,
    fabrica_navegador: Callable[[], Any] | None = None,
) -> FastAPI:
    """Monta a API. O navegador é criado uma única vez e compartilhado entre
    as requisições: é ele que guarda a conexão CDP, o lock e o rate limit."""
    fabrica = fabrica_navegador or (lambda: _navegador_real(configuracao))

    def token_valido(authorization: str | None) -> bool:
        prefixo = "Bearer "
        recebido = authorization[len(prefixo):] if authorization and authorization.startswith(prefixo) else ""
        return secrets.compare_digest(recebido.encode(), configuracao.token.encode())

    async def autorizado(authorization: str | None = Header(default=None)) -> None:
        if not token_valido(authorization):
            raise ErroApi(401, "nao_autorizado")

    @asynccontextmanager
    async def ciclo_de_vida(app: FastAPI) -> AsyncIterator[None]:
        app.state.navegador = None
        try:
            yield
        finally:
            # Para o driver do Playwright; o Chrome (systemd) continua aberto.
            navegador = app.state.navegador
            app.state.navegador = None
            fechar = getattr(navegador, "fechar", None)
            if fechar is not None:
                await fechar()

    # Dependência no nível do app: resolvida antes dos parâmetros da rota, então
    # uma requisição sem token recebe 401 mesmo com parâmetros inválidos.
    app = FastAPI(
        title="ml_service",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        dependencies=[Depends(autorizado)],
        lifespan=ciclo_de_vida,
    )
    app.state.navegador = None

    def obter_navegador(request: Request) -> Any:
        if request.app.state.navegador is None:
            request.app.state.navegador = fabrica()
        return request.app.state.navegador

    @app.exception_handler(ErroApi)
    async def erro_api(_: Request, exc: ErroApi) -> JSONResponse:
        return _erro(exc.status, exc.codigo)

    @app.exception_handler(RequestValidationError)
    async def parametros_invalidos(request: Request, __: RequestValidationError) -> JSONResponse:
        # JSON malformado é rejeitado pelo FastAPI ao ler o corpo, ANTES das
        # dependências: sem esta checagem, POST /link sem token daria 400.
        if not token_valido(request.headers.get("authorization")):
            return _erro(401, "nao_autorizado")
        return _erro(400, "parametros_invalidos")

    for classe, (status, codigo) in ERROS_NAVEGADOR.items():

        async def erro_navegador(_: Request, __: Exception, status: int = status, codigo: str = codigo) -> JSONResponse:
            return _erro(status, codigo)

        app.add_exception_handler(classe, erro_navegador)

    @app.get("/health")
    async def health(navegador: Any = Depends(obter_navegador)) -> dict[str, bool]:
        return await navegador.status()

    @app.get("/ofertas")
    async def ofertas(
        termo: str | None = Query(default=None, min_length=1, max_length=100),
        categoria: str | None = Query(default=None, max_length=60),
        tipo: Literal["todas", "relampago", "imbativeis"] = "todas",
        paginas: int = Query(default=1, ge=1, le=3),
        limite: int = Query(default=20, ge=1, le=100),
        full: bool = False,
        navegador: Any = Depends(obter_navegador),
    ) -> dict[str, list[dict[str, Any]]]:
        if termo is not None:
            try:
                slug_busca(termo)  # vazio, só espaços ou só símbolos não vira busca
            except ValueError as exc:
                raise ErroApi(400, "parametros_invalidos") from exc
        if categoria and resolver_categoria(categoria) is None:
            raise ErroApi(400, "parametros_invalidos")

        encontradas: list[dict[str, Any]] = []
        vistos: set[str] = set()
        for pagina in range(1, paginas + 1):
            url = url_busca(termo, pagina) if termo else url_ofertas(tipo, categoria, pagina, full)
            try:
                html = await navegador.baixar(url)
            except Bloqueado:
                if pagina == 1:
                    raise
                break  # página seguinte vazia = fim dos resultados; devolve o que já veio
            for oferta in extrair_produtos(html):
                if oferta["patrocinado"] or oferta["item_id"] in vistos:
                    continue
                vistos.add(oferta["item_id"])
                encontradas.append(oferta)
                if len(encontradas) >= limite:
                    return {"ofertas": encontradas}
        return {"ofertas": encontradas}

    @app.get("/lista")
    async def lista(
        url: str = Query(min_length=1, max_length=2000),
        limite: int = Query(default=40, ge=1, le=100),
        navegador: Any = Depends(obter_navegador),
    ) -> dict[str, Any]:
        """Primeira página de uma lista do ML (link bit.ly de cupom ou URL do ML)."""
        try:
            url = validar_url_lista(url)
        except ValueError as exc:
            raise ErroApi(400, "url_invalida") from exc
        url_final, html = await navegador.abrir_lista(url)
        ofertas = [o for o in extrair_produtos(html) if not o["patrocinado"]]
        return {"url_final": url_final, "ofertas": ofertas[:limite]}

    @app.post("/link")
    async def link(body: LinkRequest, navegador: Any = Depends(obter_navegador)) -> dict[str, str]:
        try:
            url = validar_url_produto(body.url)
        except ValueError as exc:
            raise ErroApi(400, "url_invalida") from exc
        return {"link": await navegador.gerar_link(url)}

    return app


_app: FastAPI | None = None


def __getattr__(nome: str) -> Any:
    # `ml_service.app:app` é criado na primeira leitura (uvicorn), não no import:
    # importar o módulo não exige ML_SERVICE_TOKEN.
    global _app
    if nome == "app":
        if _app is None:
            _app = criar_app(carregar_config())
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {nome!r}")
