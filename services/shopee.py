"""Cliente próprio da Shopee Affiliate Open API (GraphQL).

Remove a dependência do pacote opcional ``shopee_affiliate`` e assina as
requisições diretamente com ``httpx``.

Autenticação (formato confirmado na documentação oficial da Shopee Affiliate
Open Platform, affiliateshopee.com.br/documentacao, e corroborado por
integrações públicas independentes):

    Authorization: SHA256 Credential={AppId}, Timestamp={Timestamp}, Signature={Signature}
    Signature = SHA256(AppId + Timestamp + Payload + Secret)

    * Timestamp: Unix time em segundos (não milissegundos)
    * Payload: corpo JSON exato enviado ao endpoint GraphQL
    * Endpoint Brasil: https://open-api.affiliate.shopee.com.br/graphql

O repositório ``gregojoao/shopee-affiliate`` (SDK .NET, MIT) citado na tarefa
não foi localizado (HTTP 404). Em 2026-11-28 a assinatura foi validada contra a
API real (introspecção autenticada via ``scripts/smoke_shopee.py --introspect``),
assim como os tipos e campos usados aqui (ShortLinkInput, productOfferV2,
conversionReport). Antes disso, o esquema tinha sido conferido na
documentação oficial e em clientes públicos equivalentes
(bridgemekong/shopee-skill, bcat95/shopee-aff).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from config.settings import settings
from services.marketplaces.base import MarketplaceError

API_URL = "https://open-api.affiliate.shopee.com.br/graphql"

MAX_SUB_IDS = 5
_SUB_ID_RE = re.compile(r"^[A-Za-z0-9]{1,50}$")

# Parâmetros de rastreamento de terceiros que nunca devem ir para o link postado.
_TRACKING_PREFIXES = ("utm_", "af_", "fbclid", "gclid", "smtt", "sp_atk", "xptdk", "mmp_pid")


def clean_shopee_url(url: str) -> str:
    """Valida que a URL é da Shopee Brasil e remove parâmetros de tracking.

    Levanta ShopeeAPIError se o host não for ``shopee.com.br`` (ou subdomínio).
    """
    parts = urlsplit(url or "")
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or not (host == "shopee.com.br" or host.endswith(".shopee.com.br")):
        raise ShopeeAPIError("URL inválida para Shopee Brasil", code="invalid_url")
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith(_TRACKING_PREFIXES)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def validate_sub_ids(sub_ids: list[str] | None) -> list[str]:
    """Garante no máximo 5 sub_ids alfanuméricos (regra da Shopee)."""
    ids = list(sub_ids or [])
    if len(ids) > MAX_SUB_IDS:
        raise ShopeeAPIError(f"Máximo de {MAX_SUB_IDS} sub_ids", code="invalid_sub_ids")
    for sub_id in ids:
        if not _SUB_ID_RE.match(sub_id):
            raise ShopeeAPIError(f"sub_id inválido: {sub_id!r}", code="invalid_sub_ids")
    return ids


def normalize_offer(node: dict[str, Any]) -> dict[str, Any]:
    """Converte um nó de productOfferV2 para os nomes usados no agente.

    ``priceDiscountRate`` vem como percentual (ex.: 35 = 35%).
    """
    out = dict(node)
    out["discount"] = node.get("priceDiscountRate")
    for key in ("price", "commission", "ratingStar"):
        if out.get(key) is not None:
            try:
                out[key] = float(out[key])
            except (TypeError, ValueError):
                out[key] = None
    if out.get("sales") is not None:
        try:
            out["sales"] = int(out["sales"])
        except (TypeError, ValueError):
            out["sales"] = None
    for key in ("itemId", "shopId"):
        if out.get(key) is not None:
            out[key] = str(out[key])
    for key in ("periodStartTime", "periodEndTime"):
        try:
            out[key] = int(out[key]) if out.get(key) not in (None, "") else None
        except (TypeError, ValueError):
            out[key] = None
    return out


_OFFER_FIELDS = """
              itemId
              shopId
              productName
              price
              priceDiscountRate
              commission
              sales
              ratingStar
              imageUrl
              productLink
              offerLink
              periodStartTime
              periodEndTime
"""

# periodStartTime/periodEndTime do productOfferV2 são o período da OFERTA DE
# COMISSÃO, não de uma promoção: nos produtos reais vêm 2026-08-26 → 2999-12-31
# (sem fim). Não identificam oferta relâmpago; a API não tem campo nem argumento
# para isso (introspecção autenticada em 2026-11-28).
OPEN_ENDED_PERIOD_YEAR = 2900


class ShopeeAPIError(MarketplaceError):
    """Erro retornado pela Shopee Affiliate Open API."""

    def __init__(
        self,
        message: str,
        code: str | int | None = None,
        errors: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message, code)
        self.errors = errors or []


def _build_payload(query: str, variables: dict[str, Any] | None = None) -> str:
    """Serializa o corpo GraphQL; essa string exata é o que se assina."""
    body: dict[str, Any] = {"query": query}
    if variables:
        body["variables"] = variables
    # ensure_ascii: corpo 100% ASCII (acentos viram escapes \uXXXX), sem
    # depender de como o servidor decodifica UTF-8 antes de conferir a assinatura.
    return json.dumps(body, separators=(",", ":"), ensure_ascii=True)


def _sign(app_id: str, secret: str, timestamp: int, payload: str) -> str:
    return hashlib.sha256(f"{app_id}{timestamp}{payload}{secret}".encode()).hexdigest()


def _auth_headers(app_id: str, secret: str, payload: str) -> dict[str, str]:
    timestamp = int(time.time())
    signature = _sign(app_id, secret, timestamp, payload)
    return {
        "Content-Type": "application/json",
        "Authorization": (
            f"SHA256 Credential={app_id}, "
            f"Timestamp={timestamp}, "
            f"Signature={signature}"
        ),
    }


# 10030: rate limit. 10000: "System Error" — nos testes reais (2026-11-28) a
# mesma consulta alternou entre sucesso e 10000 em chamadas seguidas, ou seja,
# é transitório (provável throttling) e vale re-tentar com backoff.
TRANSIENT_CODES = {10000, 10030}


# Falha de rede e HTTP 429/5xx também são passageiras (code em texto).
TRANSIENT_HTTP = {"network", "429", "500", "502", "503", "504"}


def _is_transient(error: BaseException) -> bool:
    return isinstance(error, ShopeeAPIError) and (
        error.code in TRANSIENT_CODES or str(error.code) in TRANSIENT_HTTP
    )


# Campos usados por core/metrics.py. Validado na API real (2026-11-28,
# scripts/smoke_shopee.py --status): cada campo isolado e a combinação abaixo,
# com e sem pageInfo, são aceitos. Valores dos enums: orderStatus
# (DisplayOrderStatus) UNPAID/PENDING/COMPLETED/CANCELLED; conversionStatus
# PENDING/COMPLETED/CANCELLED. Ainda sem conversões reais na conta, então não
# foi possível confirmar se os valores vêm preenchidos; nulo conta como pendente.
CONVERSION_FIELDS = (
    "conversionId purchaseTime utmContent netCommission conversionStatus "
    "orders { orderId orderStatus items { qty itemTotalCommission } }"
)
PAGE_INFO_VARIANTS = ("pageInfo { hasNextPage scrollId }", "pageInfo { scrollId }", "")


def _int_literal(value: Any) -> str:
    """Inteiro para inserir direto na query (Int64 via variável deu "wrong type")."""
    return str(int(value))


class ShopeeService:
    """Gera links de afiliado e consulta ofertas da Shopee via Open API."""

    def __init__(
        self,
        app_id: str | None = None,
        secret: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._app_id = app_id or settings.shopee_api_app_id
        self._secret = secret or settings.shopee_api_secret
        if not self._app_id or not self._secret:
            raise ShopeeAPIError(
                "SHOPEE_API_APP_ID e SHOPEE_API_SECRET são obrigatórios. "
                "Configure-as no .env (veja .env.example) antes de iniciar o app.",
                code="missing_credentials",
            )
        self._http = http_client or httpx.AsyncClient(timeout=30.0)
        self._owns_client = http_client is None
        # Variante de pageInfo aceita pelo conversionReport (descoberta na 1ª chamada).
        self._page_info_variant: str | None = None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    async def __aenter__(self) -> ShopeeService:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.aclose()

    @property
    def is_available(self) -> bool:
        """True quando credenciais estão configuradas (validadas no construtor)."""
        return bool(self._app_id and self._secret)

    @retry(
        retry=retry_if_exception(_is_transient),
        wait=wait_exponential(multiplier=1, min=1, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def _execute(
        self, query: str, variables: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        payload = _build_payload(query, variables)
        headers = _auth_headers(self._app_id, self._secret, payload)
        try:
            response = await self._http.post(
                API_URL, content=payload.encode("utf-8"), headers=headers
            )
        except httpx.HTTPError as exc:
            # Vira MarketplaceError: o agente registra no alerta de saúde e segue.
            raise ShopeeAPIError(f"falha de rede: {type(exc).__name__}", code="network") from None
        if response.status_code >= 400:
            raise ShopeeAPIError(
                f"HTTP {response.status_code}: {response.text[:500]}",
                code=str(response.status_code),
            )
        try:
            data = response.json()
        except ValueError:
            raise ShopeeAPIError("resposta da Shopee não é JSON", code="bad_json") from None
        errors = data.get("errors")
        if errors:
            messages = []
            codes = []
            for error in errors:
                if isinstance(error, dict):
                    messages.append(str(error.get("message")))
                    ext = error.get("extensions") or {}
                    codes.append(ext.get("code"))
                else:
                    messages.append(str(error))
            raise ShopeeAPIError(
                "GraphQL error: " + "; ".join(messages),
                code=codes[0] if codes else None,
                errors=errors,
            )
        return data.get("data") or {}

    async def generate_short_link(
        self, url: str, sub_ids: list[str] | None = None
    ) -> str:
        """Gera link curto de afiliado (mutation generateShortLink).

        ``sub_ids`` aceita no máximo 5 identificadores de rastreamento.
        Levanta ShopeeAPIError quando a API recusa gerar o link.
        """
        origin = clean_shopee_url(url)
        ids = validate_sub_ids(sub_ids)
        query = (
            "mutation GenerateShortLink($input: ShortLinkInput!) "
            "{ generateShortLink(input: $input) { shortLink } }"
        )
        data = await self._execute(
            query, {"input": {"originUrl": origin, "subIds": ids}}
        )
        result = data.get("generateShortLink") if isinstance(data, dict) else None
        short_link = result.get("shortLink") if isinstance(result, dict) else None
        if not short_link:
            raise ShopeeAPIError(
                "Shopee recusou gerar o link curto; produto não será postado",
                code="link_refused",
            )
        return str(short_link)

    async def product_offer(self, shop_id: str, item_id: str) -> dict[str, Any]:
        """Consulta oferta de produto via productOfferV2."""
        query = (
            f"query {{ productOfferV2(shopId: {_int_literal(shop_id)}, itemId: {_int_literal(item_id)})"
            " { nodes {" + _OFFER_FIELDS + "} } }"
        )
        data = await self._execute(query)
        nodes = (data.get("productOfferV2") or {}).get("nodes") or []
        if not nodes:
            raise ShopeeAPIError(
                "Shopee não retornou oferta para o produto", code="offer_not_found"
            )
        return normalize_offer(nodes[0])

    async def offer_by_item_id(self, item_id: str) -> dict[str, Any] | None:
        """Oferta atual de um item só pelo itemId (sem shopId).

        Confirmado na API real em 2026-11-29: productOfferV2(itemId: X) devolve
        o item sem precisar do shopId. None se a Shopee não devolver nada.
        """
        query = (
            f"query {{ productOfferV2(itemId: {_int_literal(item_id)}, limit: 1) {{ nodes {{"
            + _OFFER_FIELDS
            + "} } }"
        )
        data = await self._execute(query)
        nodes = (data.get("productOfferV2") or {}).get("nodes") or []
        return normalize_offer(nodes[0]) if nodes and isinstance(nodes[0], dict) else None

    async def conversion_report(
        self, dias: int, *, limit: int = 100, max_pages: int = 50
    ) -> list[dict[str, Any]]:
        """Conversões dos últimos ``dias`` (conversionReport), todas as páginas.

        Cada nó traz ``utmContent`` com os sub_ids do link (ex.: ``tg-pet-p42``),
        usado por core/metrics.py para atribuir pedidos e comissão a um post.

        Comportamento observado na API real (2026-11-28):
          * Int64 como variável → "wrong type"; por isso tudo vai como literal;
          * cada campo de ``nodes`` funciona, mas a consulta com
            ``pageInfo { hasNextPage scrollId }`` falhou com "got null for
            non-null" (provável pageInfo nulo). Por isso tenta as variantes de
            ``PAGE_INFO_VARIANTS`` em ordem e guarda a que funcionou; a última
            não pagina (só a primeira página de ``limit`` conversões).
        """
        now = int(time.time())
        start = now - max(1, dias) * 86400
        variants = (
            [self._page_info_variant] if self._page_info_variant is not None else list(PAGE_INFO_VARIANTS)
        )

        def build(page_info: str, scroll_id: str | None) -> str:
            scroll = f", scrollId: {json.dumps(scroll_id)}" if scroll_id else ""
            return (
                "query { conversionReport("
                f"purchaseTimeStart: {_int_literal(start)}, purchaseTimeEnd: {_int_literal(now)}, "
                f"limit: {_int_literal(limit)}{scroll}) {{ nodes {{ {CONVERSION_FIELDS} }} {page_info} }} }}"
            )

        report: dict[str, Any] = {}
        last_error: ShopeeAPIError | None = None
        for page_info in variants:
            try:
                data = await self._execute(build(page_info, None))
            except ShopeeAPIError as exc:
                if "null for non-null" not in str(exc):
                    raise
                last_error = exc
                continue
            self._page_info_variant = page_info
            report = data.get("conversionReport") or {}
            break
        else:
            raise last_error or ShopeeAPIError("conversionReport falhou", code="report_failed")

        nodes: list[dict[str, Any]] = [n for n in report.get("nodes") or [] if isinstance(n, dict)]
        if not self._page_info_variant:
            if len(nodes) >= limit:
                logger.warning(
                    f"conversionReport sem paginação: {len(nodes)} conversões (limite {limit}); "
                    "as mais antigas da janela podem ter ficado de fora"
                )
            return nodes

        for _ in range(max_pages - 1):
            page = report.get("pageInfo") or {}
            scroll_id = page.get("scrollId")
            has_next = page.get("hasNextPage", True)  # variante sem hasNextPage: segue enquanto vier scrollId
            if not has_next or not scroll_id:
                break
            data = await self._execute(build(self._page_info_variant, scroll_id))
            report = data.get("conversionReport") or {}
            batch = [n for n in report.get("nodes") or [] if isinstance(n, dict)]
            if not batch:
                break
            nodes.extend(batch)
        return nodes

    async def search_products(
        self, keyword: str, limit: int = 20, sort_type: int | None = None
    ) -> list[dict[str, Any]]:
        """Busca ofertas de produtos por keyword (config/routing.py) via productOfferV2.

        ``sort_type`` (padrão: SHOPEE_SORT_TYPE; 2 = mais vendidos) ordena o
        resultado; 0 desliga a ordenação e usa a relevância da Shopee. Com
        SHOPEE_AMS_ONLY, só ofertas AMS (``isAMSOffer: true``).
        """
        sort = settings.shopee_sort_type if sort_type is None else sort_type
        sort_arg = f", sortType: {_int_literal(sort)}" if sort else ""
        ams_arg = ", isAMSOffer: true" if settings.shopee_ams_only else ""
        query = (
            "query ProductSearch($keyword: String) {"
            f" productOfferV2(keyword: $keyword, limit: {_int_literal(limit)}{sort_arg}{ams_arg}) {{ nodes {{"
            + _OFFER_FIELDS
            + "} } }"
        )
        data = await self._execute(query, {"keyword": keyword})
        nodes = (data.get("productOfferV2") or {}).get("nodes") or []
        if not isinstance(nodes, list):
            return []
        return [normalize_offer(n) for n in nodes if isinstance(n, dict)]
