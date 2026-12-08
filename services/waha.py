"""Cliente HTTP do WAHA (https://waha.devlike.pro), motor GOWS.

O WAHA roda em container próprio e é o único que guarda a sessão do WhatsApp;
aqui só há a chave da API, que vai no cabeçalho ``X-Api-Key`` e nunca aparece
em erro ou log.

Nenhuma chamada é repetida: um envio sem resposta pode ter saído, e repetir
duplicaria a mensagem no grupo. ``WahaError.uncertain`` marca esse caso.

Endpoints e formatos conferidos na documentação e no código da versão 2026.11.1.
"""
from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_ERROR_CHARS = 160
GROUP_SUFFIX = "@g.us"

# Códigos próprios de WahaError (os demais são o status HTTP).
NO_CONNECTION = "sem_conexao"
NETWORK = "rede"
BAD_RESPONSE = "resposta_invalida"

# O WAHA não converte imagem: o tipo informado precisa ser o do arquivo.
_IMAGE_TYPES = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}


class WahaError(RuntimeError):
    """Falha ao falar com o WAHA (mensagem sem a chave da API).

    ``uncertain=True`` quando não dá para saber se a mensagem saiu (timeout de
    leitura, erro 5xx): nunca reenviar automaticamente.
    """

    def __init__(self, code: str | int, message: str, *, uncertain: bool = False):
        super().__init__(message)
        self.code = code
        self.uncertain = uncertain

    @property
    def transient(self) -> bool:
        """WAHA fora do ar ou instável (e não chave errada ou sessão inexistente)."""
        if isinstance(self.code, int):
            return self.code >= 500 or self.code == 429
        return True


def image_mimetype(url: str) -> str:
    """Tipo da imagem pela extensão da URL."""
    path = urlsplit(url).path.lower()
    return next((mime for ext, mime in _IMAGE_TYPES.items() if path.endswith(ext)), "image/jpeg")


def sniff_mimetype(data: bytes) -> str | None:
    """Tipo da imagem pelo conteúdo (None se não for JPEG nem PNG)."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return None


def _filename(mimetype: str) -> str:
    return "oferta." + ("jpg" if mimetype == "image/jpeg" else mimetype.split("/")[1])


def _message_id(data: dict[str, Any]) -> str:
    """Id da mensagem enviada ("" se a resposta não trouxer um)."""
    value = data.get("id")
    if isinstance(value, dict):  # outros motores
        value = value.get("_serialized") or value.get("id")
    return str(value or "")


def _group(item: Any) -> tuple[str, str] | None:
    """(id, nome) de um grupo: ``JID``/``Name`` no GOWS, ``id``/``subject`` nos outros motores."""
    if not isinstance(item, dict):
        return None
    group_id = item.get("JID") or item.get("id")
    if isinstance(group_id, dict):
        group_id = group_id.get("_serialized")
    if not isinstance(group_id, str) or not group_id.endswith(GROUP_SUFFIX):
        return None
    return group_id, str(item.get("Name") or item.get("subject") or item.get("name") or "")


class WahaClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        session: str = "default",
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        self.session = session
        self._key = api_key
        self._sleep = sleep
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers={"X-Api-Key": api_key}, timeout=timeout, transport=transport,
        )

    def _error_text(self, response: httpx.Response) -> str:
        """Trecho curto do erro devolvido pelo WAHA, com a chave mascarada."""
        try:
            body = response.json()
        except ValueError:
            return ""
        if not isinstance(body, dict):
            return ""
        raw = body.get("error") or body.get("message") or ""
        text = " ".join(str(raw).split())
        if self._key:
            text = text.replace(self._key, "***")
        return text[:MAX_ERROR_CHARS]

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = await self._client.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # A requisição comprovadamente não chegou ao WAHA.
            raise WahaError(NO_CONNECTION, f"WAHA inacessível ({type(exc).__name__})") from None
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            # Só o tipo: a mensagem do httpx pode trazer a URL inteira.
            raise WahaError(NETWORK, f"WAHA sem resposta ({type(exc).__name__})", uncertain=True) from None
        status = response.status_code
        if not 200 <= status < 300:
            detail = self._error_text(response)
            raise WahaError(status, f"WAHA HTTP {status}" + (f": {detail}" if detail else ""), uncertain=status >= 500)
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError:
            raise WahaError(BAD_RESPONSE, "WAHA: resposta não é JSON", uncertain=True) from None

    async def _post(self, path: str, chat_id: str, **payload: Any) -> dict[str, Any]:
        data = await self._request("POST", path, json={"session": self.session, "chatId": chat_id, **payload})
        return data if isinstance(data, dict) else {}

    # --- sessão ---
    async def session_status(self) -> str:
        """WORKING, STARTING, SCAN_QR_CODE, STOPPED, FAILED..."""
        data = await self._request("GET", f"/api/sessions/{quote(self.session, safe='')}")
        status = data.get("status") if isinstance(data, dict) else None
        if not isinstance(status, str) or not status:
            raise WahaError(BAD_RESPONSE, "WAHA: resposta sem o status da sessão")
        return status.upper()

    # --- envio ---
    async def send_image(self, chat_id: str, image_url: str, caption: str) -> str:
        """Envia a imagem (o próprio WAHA baixa a URL) com legenda. Retorna o id da mensagem."""
        mimetype = image_mimetype(image_url)
        file = {"url": image_url, "mimetype": mimetype, "filename": _filename(mimetype)}
        return _message_id(await self._post("/api/sendImage", chat_id, file=file, caption=caption))

    async def send_image_data(self, chat_id: str, data: bytes, mimetype: str, caption: str) -> str:
        """Envia os bytes da imagem (base64 no pedido), para imagem sem URL pública."""
        file = {
            "data": base64.b64encode(data).decode("ascii"), "mimetype": mimetype, "filename": _filename(mimetype),
        }
        return _message_id(await self._post("/api/sendImage", chat_id, file=file, caption=caption))

    async def send_text(self, chat_id: str, text: str) -> str:
        return _message_id(await self._post("/api/sendText", chat_id, text=text))

    async def typing(self, chat_id: str, seconds: float) -> None:
        """Mostra "digitando..." no chat por ``seconds`` segundos."""
        await self._post("/api/startTyping", chat_id)
        await self._sleep(seconds)
        await self._post("/api/stopTyping", chat_id)

    # --- grupos ---
    async def list_groups(self) -> list[tuple[str, str]]:
        """(id, nome) dos grupos da conta, por nome."""
        path = f"/api/{quote(self.session, safe='')}/groups"
        data = await self._request("GET", path, params={"exclude": "participants"})
        items = list(data.values()) if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise WahaError(BAD_RESPONSE, "WAHA: lista de grupos em formato inesperado")
        groups = [g for g in map(_group, items) if g]
        return sorted(groups, key=lambda g: (g[1].lower(), g[0]))

    async def aclose(self) -> None:
        await self._client.aclose()
