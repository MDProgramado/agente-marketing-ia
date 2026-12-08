"""Foto do /ml (file_id do Telegram) nos grupos do WhatsApp. httpx.MockTransport, sem rede."""
from __future__ import annotations

import asyncio
import base64
import json
import logging

import httpx
import pytest
from loguru import logger

import services.telegram as telegram_mod
from services.sinks.waha_group import MAX_PHOTO_BYTES, WahaGroupSink
from services.telegram import TelegramError, TelegramService
from services.waha import WahaClient, sniff_mimetype
from tests.test_waha_group import ADMIN, NOW, PET, Rng, add, status_of, waha  # noqa: F401  (fixture)

# Baixa entropia de propósito: o gitleaks do CI não confunde com segredo real.
TOKEN = "123:" + "t" * 35
FILE_ID = "AgACAgEAAxkBAAI-file-id"
JPEG = b"\xff\xd8\xff\xe0" + b"j" * 100
PNG = b"\x89PNG\r\n\x1a\n" + b"p" * 100


def run(coro):
    return asyncio.run(coro)


class TelegramApi:
    """Bot API falsa: getFile, download e sendMessage."""

    def __init__(self, data=JPEG, get_file=None, download=None, size=None):
        self.data, self.get_file, self.download, self.size = data, get_file, download, size
        self.requests: list[httpx.Request] = []

    @property
    def methods(self):
        return ["download" if r.url.path.startswith("/file/") else r.url.path.split("/")[-1] for r in self.requests]

    def __call__(self, request):
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/getFile"):
            result = self.get_file or httpx.Response(200, json={"ok": True, "result": {
                "file_path": "photos/file_1.jpg", "file_size": len(self.data) if self.size is None else self.size,
            }})
        elif path == f"/file/bot{TOKEN}/photos/file_1.jpg":
            result = self.download or httpx.Response(200, content=self.data)
        else:
            result = httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})
        if isinstance(result, Exception):
            raise result
        return result


class WahaApi:
    def __init__(self):
        self.sent: list[tuple[str, dict]] = []
        self.raw = b""

    def __call__(self, request):
        self.raw += str(request.url).encode() + repr(request.headers.raw).encode() + request.content
        if request.url.path.startswith("/api/sessions/"):
            return httpx.Response(200, json={"status": "WORKING"})
        if request.url.path.startswith("/api/send"):
            self.sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(201, json={"id": "m1"})


@pytest.fixture
def logs():
    """Tudo o que sai no loguru e no logging padrão (httpx/httpcore), em nível DEBUG."""
    lines: list[str] = []
    sink_id = logger.add(lambda m: lines.append(str(m)), level="DEBUG")
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    root, level = logging.getLogger(), logging.getLogger().level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield lines
    root.setLevel(level)
    root.removeHandler(handler)
    logger.remove(sink_id)


def send(api: TelegramApi) -> WahaApi:
    """Um tick do sink com o TelegramService e o WahaClient de verdade."""
    waha_api = WahaApi()

    async def go():
        async def no_sleep(_):
            return None

        async with httpx.AsyncClient(transport=httpx.MockTransport(api), follow_redirects=True) as http:
            client = WahaClient("http://waha.test", "k" * 32, transport=httpx.MockTransport(waha_api), sleep=no_sleep)
            sink = WahaGroupSink(TelegramService(http, TOKEN), client, ADMIN, rng=Rng())
            assert await sink.process(NOW) == 1
            await client.aclose()

    run(go())
    return waha_api


@pytest.mark.parametrize("data, mimetype, filename", [
    (JPEG, "image/jpeg", "oferta.jpg"), (PNG, "image/png", "oferta.png"),
])
def test_file_id_e_baixado_e_enviado_em_base64(waha, logs, data, mimetype, filename):  # noqa: F811
    pid = add(image_url=FILE_ID)
    api = TelegramApi(data)
    waha_api = send(api)
    assert api.methods == ["getFile", "download"]
    assert json.loads(api.requests[0].content) == {"file_id": FILE_ID}
    assert waha_api.sent == [("/api/sendImage", {
        "session": "default", "chatId": PET, "caption": "*legenda*",
        "file": {"data": base64.b64encode(data).decode(), "mimetype": mimetype, "filename": filename},
    })]
    assert status_of(pid) == "published"
    # O token do bot não chega ao WAHA nem a log nenhum.
    assert TOKEN.encode() not in waha_api.raw
    assert logs and TOKEN not in "\n".join(logs)


@pytest.mark.parametrize("url", ["https://cdn/x.jpg", "http://cdn/x.jpg"])
def test_url_normal_continua_indo_por_url(waha, url):  # noqa: F811
    add(image_url=url)
    api = TelegramApi()
    (path, body), = send(api).sent
    assert path == "/api/sendImage"
    assert body["file"]["url"] == url and "data" not in body["file"]
    assert api.requests == []


BIG = b"\xff\xd8\xff" + b"x" * MAX_PHOTO_BYTES


@pytest.mark.parametrize("api", [
    TelegramApi(get_file=httpx.Response(400, json={"ok": False, "description": "Bad Request: invalid file_id"})),
    TelegramApi(get_file=httpx.Response(200, json={"ok": True, "result": {}})),
    TelegramApi(get_file=httpx.Response(200, json=["inesperado"])),
    TelegramApi(get_file=httpx.ConnectError(f"https://api.telegram.org/bot{TOKEN}/getFile")),
    TelegramApi(download=httpx.Response(404)),
    TelegramApi(download=httpx.Response(302, headers={"location": "https://outro.test/x"})),
    TelegramApi(download=httpx.ReadTimeout(f"https://api.telegram.org/file/bot{TOKEN}/x")),
    TelegramApi(download=RuntimeError(f"https://api.telegram.org/file/bot{TOKEN}/x")),
    TelegramApi(size=MAX_PHOTO_BYTES + 1),
    TelegramApi(BIG, size=0),  # getFile sem o tamanho: corta no download
    TelegramApi(b"<html>nao e imagem</html>"),
], ids=["getfile-400", "sem-file-path", "getfile-estranho", "getfile-rede", "download-404", "redirect",
        "download-timeout", "erro-inesperado", "grande-no-getfile", "grande-no-download", "nao-e-imagem"])
def test_foto_que_falha_cai_para_texto_sem_vazar_o_token(waha, logs, api):  # noqa: F811
    pid = add(image_url=FILE_ID)
    waha_api = send(api)
    assert [(path, body["text"]) for path, body in waha_api.sent] == [("/api/sendText", "*legenda*")]
    assert status_of(pid) == "published"
    out = "\n".join(logs)
    assert "vai só com texto" in out and "WARNING" in out
    assert TOKEN not in out and "/file/bot" not in out
    assert TOKEN.encode() not in waha_api.raw
    assert not any("outro.test" in str(r.url) for r in api.requests)


def test_foto_no_limite_de_5_mb_passa(waha):  # noqa: F811
    add(image_url=FILE_ID)
    data = BIG[:MAX_PHOTO_BYTES]
    (path, body), = send(TelegramApi(data)).sent
    assert path == "/api/sendImage" and base64.b64decode(body["file"]["data"]) == data


def test_download_travado_tem_tempo_maximo(monkeypatch):
    monkeypatch.setattr(telegram_mod, "DOWNLOAD_TIMEOUT_SECONDS", 0.05)

    async def handler(request):
        if request.url.path.endswith("/getFile"):
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "x.jpg"}})
        await asyncio.sleep(30)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await TelegramService(http, TOKEN).download_file(FILE_ID, 100)

    with pytest.raises(TelegramError, match="TimeoutError") as exc:
        run(go())
    assert TOKEN not in str(exc.value) and exc.value.__cause__ is None


def test_tipo_da_imagem_pelo_conteudo():
    assert (sniff_mimetype(JPEG), sniff_mimetype(PNG)) == ("image/jpeg", "image/png")
    assert sniff_mimetype(b"GIF89a") is None and sniff_mimetype(b"") is None
