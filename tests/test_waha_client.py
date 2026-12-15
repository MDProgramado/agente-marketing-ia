"""WahaClient com httpx.MockTransport. Sem rede e sem WhatsApp real."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from scripts import waha_groups
from services.waha import NO_CONNECTION, WahaClient, WahaError

# Baixa entropia de propósito: o gitleaks do CI não confunde com segredo real.
KEY = "k" * 32
GROUP = "120363000000000001@g.us"
IMAGE = "https://cf.shopee.com.br/file/abc"


def run(coro):
    return asyncio.run(coro)


class Server:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        result = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(result, Exception):
            raise result
        return result

    @property
    def calls(self) -> list[tuple[str, str]]:
        return [(r.method, r.url.path) for r in self.requests]

    def body(self, i: int = 0) -> dict:
        return json.loads(self.requests[i].content)


def client_with(*responses, **kw) -> tuple[WahaClient, Server]:
    server = Server(*responses)
    return WahaClient("http://waha.test:3000/", KEY, transport=httpx.MockTransport(server), **kw), server


def ok(data, status=201):
    return httpx.Response(status, json=data)


def test_send_image_manda_o_payload_do_waha_e_devolve_o_id():
    client, server = client_with(ok({"id": f"true_{GROUP}_ABC", "_data": {}}))
    assert run(client.send_image(GROUP, IMAGE, "*Fone*")) == f"true_{GROUP}_ABC"
    assert server.calls == [("POST", "/api/sendImage")]
    assert server.requests[0].headers["X-Api-Key"] == KEY
    assert server.body() == {
        "session": "default", "chatId": GROUP, "caption": "*Fone*",
        "file": {"url": IMAGE, "mimetype": "image/jpeg", "filename": "oferta.jpg"},
    }


@pytest.mark.parametrize("url, mimetype, filename", [
    ("https://x/a.PNG?v=1", "image/png", "oferta.png"),
    ("https://x/a.webp", "image/webp", "oferta.webp"),
    ("https://x/a.jpeg", "image/jpeg", "oferta.jpg"),
])
def test_tipo_da_imagem_pela_extensao(url, mimetype, filename):
    client, server = client_with(ok({"id": "1"}))
    run(client.send_image(GROUP, url, ""))
    assert (server.body()["file"]["mimetype"], server.body()["file"]["filename"]) == (mimetype, filename)


def test_send_text():
    client, server = client_with(ok({"id": "m1"}), session="ofertas")
    assert run(client.send_text(GROUP, "oi")) == "m1"
    assert server.calls == [("POST", "/api/sendText")]
    assert server.body() == {"session": "ofertas", "chatId": GROUP, "text": "oi"}


def test_envio_aceito_sem_id_nao_e_erro():
    client, _ = client_with(httpx.Response(201))
    assert run(client.send_text(GROUP, "oi")) == ""


def test_session_status():
    client, server = client_with(ok({"name": "default", "status": "SCAN_QR_CODE"}, 200))
    assert run(client.session_status()) == "SCAN_QR_CODE"
    assert server.calls == [("GET", "/api/sessions/default")]


def test_session_status_sem_status_e_erro():
    client, _ = client_with(ok({}, 200))
    with pytest.raises(WahaError):
        run(client.session_status())


def test_digitacao_comeca_espera_e_para():
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    client, server = client_with(ok({"result": True}), sleep=sleep)
    run(client.typing(GROUP, 3))
    assert server.calls == [("POST", "/api/startTyping"), ("POST", "/api/stopTyping")]
    assert server.body(1) == {"session": "default", "chatId": GROUP}
    assert waits == [3]


def test_list_groups_no_formato_do_gows():
    client, server = client_with(ok([
        {"JID": GROUP, "Name": "Pet", "Participants": []},
        {"JID": "120363000000000002@g.us", "Name": "Beleza"},
        {"JID": "5511999999999@s.whatsapp.net", "Name": "não é grupo"},
        "lixo",
    ], 200))
    assert run(client.list_groups()) == [("120363000000000002@g.us", "Beleza"), (GROUP, "Pet")]
    assert server.calls == [("GET", "/api/default/groups")]
    assert dict(server.requests[0].url.params) == {"exclude": "participants"}


@pytest.mark.parametrize("data", [
    [{"id": GROUP, "subject": "Pet"}],
    {GROUP: {"id": GROUP, "subject": "Pet"}},
    [{"id": {"_serialized": GROUP}, "name": "Pet"}],
])
def test_list_groups_nos_outros_formatos(data):
    client, _ = client_with(ok(data, 200))
    assert run(client.list_groups()) == [(GROUP, "Pet")]


@pytest.mark.parametrize("failure, code, uncertain, transient", [
    (httpx.ConnectError("x"), NO_CONNECTION, False, True),
    (httpx.ConnectTimeout("x"), NO_CONNECTION, False, True),
    (httpx.ReadTimeout("x"), "rede", True, True),
    (httpx.Response(500, json={"message": "falhou"}), 500, True, True),
    (httpx.Response(422, json={"error": "Session status is not as expected"}), 422, False, False),
    (httpx.Response(401, json={"message": "Unauthorized"}), 401, False, False),
    (httpx.Response(404, text="nada"), 404, False, False),
    (httpx.Response(201, text="<html>"), "resposta_invalida", True, True),
])
def test_erros_viram_waha_error_e_nada_e_repetido(failure, code, uncertain, transient):
    client, server = client_with(failure)
    with pytest.raises(WahaError) as exc:
        run(client.send_text(GROUP, "oi"))
    assert (exc.value.code, exc.value.uncertain, exc.value.transient) == (code, uncertain, transient)
    assert len(server.requests) == 1


def test_erro_nunca_traz_a_chave():
    client, _ = client_with(httpx.Response(400, json={"message": f"chave {KEY} recusada " + "x" * 500}))
    with pytest.raises(WahaError) as exc:
        run(client.send_text(GROUP, "oi"))
    assert KEY not in str(exc.value) and "***" in str(exc.value)
    assert len(str(exc.value)) < 200
    client, _ = client_with(httpx.ReadError(f"header {KEY}"))
    with pytest.raises(WahaError) as exc:
        run(client.send_text(GROUP, "oi"))
    assert KEY not in str(exc.value) and exc.value.__cause__ is None


# --- scripts/waha_groups.py ---

def test_script_lista_grupos_sem_mostrar_a_chave(capsys):
    client, _ = client_with(ok({"status": "WORKING"}, 200), ok([{"JID": GROUP, "Name": "Pet"}], 200))
    assert run(waha_groups.main(client)) == 0
    out = capsys.readouterr().out
    assert f"{GROUP}  Pet" in out and f'WHATSAPP_GROUPS={{"grupo_pet": "{GROUP}"}}' in out
    assert KEY not in out


def test_script_avisa_sessao_sem_login_e_erro(capsys):
    client, server = client_with(ok({"status": "SCAN_QR_CODE"}, 200))
    assert run(waha_groups.main(client)) == 1
    assert len(server.requests) == 1
    client, _ = client_with(httpx.Response(401, json={"message": "Unauthorized"}))
    assert run(waha_groups.main(client)) == 1
    assert "401" in capsys.readouterr().err


def test_script_sem_chave(monkeypatch, capsys):
    monkeypatch.setattr(waha_groups.settings, "waha_api_key", "")
    assert run(waha_groups.main()) == 1
    assert "WAHA_API_KEY" in capsys.readouterr().err
