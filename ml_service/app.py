"""API HTTP do serviço de descoberta e links do Mercado Livre.

Rodar com: uvicorn ml_service.app:app (na VPS: ml_service/deploy/ml-service.service)
"""
from __future__ import annotations

import secrets
from collections.abc import Callable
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
)
from ml_service.config import Config, carregar_config
from ml_service.parser import extrair_produtos
from ml_service.urls import resolver_categoria, url_busca, url_ofertas, validar_url_produto

# Exceção do navegador -> (status HTTP, código no corpo {"erro": ...}).
ERROS_NAVEGADOR: dict[type[Exception], tuple[int, str]] = {
    LimiteExcedido: (429, "limite_excedido"),
    Bloqueado: (502, "bloqueado"),
    SemBotaoAfiliado: (502, "sem_botao_afiliado"),
    CdpIndisponivel: (503, "cdp_indisponivel"),
    SessaoExpirada: (503, "sessao_expirada"),
    TempoEsgotado: (504, "tempo_esgotado"),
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
    from playwright.async_api import async_playwright

    return Navegador(
        configuracao.cdp_url,
        async_playwright,
        min_interval=configuracao.min_interval_seconds,
        max_links_per_hour=configuracao.max_links_per_hour,
        page_timeout_ms=configuracao.page_timeout_ms,
    )


def criar_app(
    configuracao: Config,
    fabrica_navegador: Callable[[], Any] | None = None,
) -> FastAPI:
    """Monta a API. O navegador é criado uma única vez e compartilhado entre
    as requisições: é ele que guarda a conexão CDP, o lock e o rate limit."""
    fabrica = fabrica_navegador or (lambda: _navegador_real(configuracao))

    async def autorizado(authorization: str | None = Header(default=None)) -> None:
        prefixo = "Bearer "
        recebido = authorization[len(prefixo):] if authorization and authorization.startswith(prefixo) else ""
        if not secrets.compare_digest(recebido.encode(), configuracao.token.encode()):
            raise ErroApi(401, "nao_autorizado")

    # Dependência no nível do app: resolvida antes dos parâmetros da rota, então
    # uma requisição sem token recebe 401 mesmo com parâmetros inválidos.
    app = FastAPI(
        title="ml_service",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        dependencies=[Depends(autorizado)],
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
    async def parametros_invalidos(_: Request, __: RequestValidationError) -> JSONResponse:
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
        navegador: Any = Depends(obter_navegador),
    ) -> dict[str, list[dict[str, Any]]]:
        if termo is not None and not termo.strip():
            raise ErroApi(400, "parametros_invalidos")
        if categoria and resolver_categoria(categoria) is None:
            raise ErroApi(400, "parametros_invalidos")

        encontradas: list[dict[str, Any]] = []
        vistos: set[str] = set()
        for pagina in range(1, paginas + 1):
            url = url_busca(termo, pagina) if termo else url_ofertas(tipo, categoria, pagina)
            for oferta in extrair_produtos(await navegador.baixar(url)):
                if oferta["patrocinado"] or oferta["item_id"] in vistos:
                    continue
                vistos.add(oferta["item_id"])
                encontradas.append(oferta)
                if len(encontradas) >= limite:
                    return {"ofertas": encontradas}
        return {"ofertas": encontradas}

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
