"""Aprovar e rejeitar posts pelo bot admin (sem Hermes), via core/operator.py."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.operator as op
from config.settings import engine
from core.admin_bot import MAX_TELEGRAM_MESSAGE, AdminBot, strip_tags
from models.db import AuditLog, ScheduledPost
from tests.test_whatsapp_queue import ADMIN, FakeTelegram, _update

NOW = datetime(2026, 11, 27, 15, 0, tzinfo=UTC)


def run(coro):
    return asyncio.run(coro)


async def _post(status="awaiting_approval", **kw):
    async with AsyncSession(engine) as s:
        data = {
            "product_name": f"P {status}",
            "channel_id": "-100pet",
            "niche": "pet",
            "image_url": "https://i",
            "caption": "c",
            "scheduled_time": NOW,
            "created_at": NOW,
            "status": status,
        }
        data.update(kw)
        p = ScheduledPost(**data)
        s.add(p)
        await s.commit()
        await s.refresh(p)
        return p.id


async def _status(pid):
    async with AsyncSession(engine) as s:
        return (await s.get(ScheduledPost, pid)).status


async def _audit():
    async with AsyncSession(engine) as s:
        rows = (await s.execute(select(AuditLog).order_by(AuditLog.id))).scalars().all()
        return [(a.actor, a.tool, a.ok, json.loads(a.args)) for a in rows]


def _bot():
    return AdminBot(FakeTelegram(), ADMIN)


def _say(bot, text, chat=ADMIN):
    return run(bot.handle_update(_update(text, chat=chat)))


# --- /aprovar ---

def test_aprovar_libera_post_e_item_do_whatsapp(fresh_db):
    tg = run(_post())
    wa = run(_post("wa_held", destination="whatsapp", parent_post_id=tg))
    bot = _bot()
    assert f"Post #{tg} aprovado" in _say(bot, f"/aprovar {tg}")
    assert run(_status(tg)) == "pending"
    assert run(_status(wa)) == "wa_queued"
    assert run(_audit()) == [("admin", "approve_post", True, {"post_id": tg})]
    # A resposta enviada ao Telegram passou por um único html.escape.
    assert bot.telegram.messages[-1] == (ADMIN, f"✅ Post #{tg} aprovado (vai para a fila de publicação).")


def test_aprovar_id_inexistente_em_outro_status_e_invalido(fresh_db):
    pub = run(_post(status="published"))
    bot = _bot()
    assert _say(bot, "/aprovar 999") == "Post #999: post 999 não existe."
    assert "não está aguardando aprovação (status: published)" in _say(bot, f"/aprovar {pub}")
    assert run(_status(pub)) == "published"
    for bad in ("/aprovar", "/aprovar abc", "/aprovar -1", "/aprovar 1234567890", "/aprovar " + "9" * 30):
        assert _say(bot, bad) == "Uso: /aprovar <número do post>"
    # Só as duas chamadas que chegaram ao operator ficam no audit_log, ambas como erro do admin.
    assert [(a, t, ok) for a, t, ok, _ in run(_audit())] == [
        ("admin", "approve_post", False), ("admin", "approve_post", False)
    ]


# --- /rejeitar ---

def test_rejeitar_com_motivo_rejeita_post_e_item_do_whatsapp(fresh_db):
    tg = run(_post(status="pending"))
    wa = run(_post("wa_queued", destination="whatsapp", parent_post_id=tg))
    bot = _bot()
    assert _say(bot, f"/rejeitar {tg} foto ruim <b>") == f"🚫 Post #{tg} rejeitado."
    assert run(_status(tg)) == "rejected" and run(_status(wa)) == "rejected"
    assert run(_audit()) == [("admin", "reject_post", True, {"post_id": tg, "reason": "foto ruim <b>"})]


def test_rejeitar_sem_motivo(fresh_db):
    pid = run(_post())
    assert "rejeitado" in _say(_bot(), f"/rejeitar {pid}")
    assert run(_audit())[0][3] == {"post_id": pid, "reason": ""}


def test_rejeitar_erros(fresh_db):
    pub = run(_post(status="published"))
    pid = run(_post())
    bot = _bot()
    assert _say(bot, "/rejeitar 999 x") == "Post #999: post 999 não existe."
    assert "não pode ser rejeitado (status: published)" in _say(bot, f"/rejeitar {pub}")
    for bad in ("/rejeitar", "/rejeitar abc motivo", "/rejeitar 1234567890 motivo"):
        assert _say(bot, bad) == "Uso: /rejeitar <número do post> [motivo]"
    assert "até 200 caracteres" in _say(bot, f"/rejeitar {pid} " + "x" * (op.MAX_REASON + 1))
    assert run(_status(pid)) == "awaiting_approval"
    assert "Motivo" not in _say(bot, f"/rejeitar {pid} " + "x" * op.MAX_REASON)
    assert run(_status(pid)) == "rejected"


# --- só o admin ---

def test_usuario_nao_admin_e_ignorado(fresh_db):
    pid = run(_post())
    bot = _bot()
    for cmd in (f"/aprovar {pid}", f"/rejeitar {pid}", "/aprovar_todos", "/pendentes"):
        assert _say(bot, cmd, chat="999") is None
    assert run(_status(pid)) == "awaiting_approval"
    assert bot.telegram.messages == []
    assert run(_audit()) == []


# --- /pendentes ---

def test_strip_tags_basico():
    assert strip_tags("<b>Oferta</b> <a href='x'>link</a>") == "Oferta link"
    assert strip_tags("A &amp; B &#39;C&#39;") == "A & B 'C'"
    assert strip_tags("") == ""
    assert strip_tags(None) == ""
    assert strip_tags("texto sem tag") == "texto sem tag"


def test_aprovar_todos_sem_pendentes_anterior(fresh_db):
    assert _say(_bot(), "/aprovar_todos") == "Rode /pendentes antes e confira a lista."


def test_pendentes_vazio(fresh_db):
    run(_post(status="published"))
    assert _say(_bot(), "/pendentes") == "Nenhum post aguardando aprovação ou na fila."


def test_pendentes_com_itens(fresh_db):
    async def with_details():
        async with AsyncSession(engine) as s:
            p = ScheduledPost(product_name="Fone <script>x</script> " + "x" * 200, channel_id="-100pet", niche="pet",
                              image_url="https://i", caption="<b>Oferta</b> &amp; <a href='x'>top</a> " + "z" * 400,
                              status="awaiting_approval", scheduled_time=NOW,
                              price=89.9, coupon_code="FONE10", affiliate_link="https://s.shopee.com.br/a1")
            s.add(p)
            await s.commit()
            await s.refresh(p)
            return p.id

    a = run(with_details())
    b = run(_post(status="pending", caption="sem tags"))
    run(_post(status="published"))
    bot = _bot()
    text = _say(bot, "/pendentes")
    assert f"#{a} · ⏳ aguardando · pet" in text and f"#{b} · 🕒 na fila · pet" in text
    assert "<script>x</script>" in text
    assert "R$ 89.90 · cupom FONE10" in text and "https://s.shopee.com.br/a1" in text
    assert "sem preço · sem cupom" in text
    assert "Texto: Oferta & top " in text
    assert "<b>" not in text.split("Texto: ")[1] and "<a href" not in text
    previews = [part.split("\n\n#")[0] for part in text.split("Texto: ")[1:]]
    assert any(len(p) == 250 and p.startswith("Oferta & top ") for p in previews)
    sent = bot.telegram.messages[-1][1]
    assert "&lt;script&gt;x&lt;/script&gt;" in sent
    assert "<script>x</script>" not in sent
    assert run(_audit()) == [("admin", "list_pending_posts", True, {"limit": 10, "include_caption": True})]


def test_pendentes_mostra_no_maximo_10(fresh_db):
    for _ in range(12):
        run(_post())
    assert _say(_bot(), "/pendentes").count("⏳ aguardando") == 10


def test_pendentes_divide_em_mensagens_sem_cortar_item(fresh_db):
    for i in range(10):
        run(_post(caption=f"<b>Item {i}</b> " + ("texto " * 80), product_name=f"Produto {i} " + ("x" * 60)))
    bot = _bot()
    reply = _say(bot, "/pendentes")
    assert isinstance(reply, list)
    assert len(reply) > 1
    assert all(len(m) <= MAX_TELEGRAM_MESSAGE for m in reply)
    joined = "\n\n".join(reply)
    for i in range(10):
        assert f"Produto {i} " in joined
        assert f"Texto: Item {i} " in joined
    assert bot.telegram.messages and len(bot.telegram.messages) == len(reply)
    assert all(len(m[1]) <= MAX_TELEGRAM_MESSAGE for m in bot.telegram.messages)


# --- /ver ---

def test_ver_completo_e_erros(fresh_db):
    pid = run(_post(caption="<b>Oferta</b> &amp; top", price=49.9, coupon_code="CUPOM10",
                    affiliate_link="https://s.shopee.com.br/a1"))
    bot = _bot()
    text = _say(bot, f"/ver {pid}")
    assert f"Post #{pid} · aguardando aprovação" in text
    assert "Nicho: pet" in text
    assert "Preço: R$ 49.90" in text
    assert "Cupom: CUPOM10" in text
    assert "Link: https://s.shopee.com.br/a1" in text
    assert "Legenda:\nOferta & top" in text
    assert "<b>" not in text

    assert _say(bot, "/ver 999") == "Post #999: post 999 não existe."
    for bad in ("/ver", "/ver abc", "/ver -1", "/ver 1234567890"):
        assert _say(bot, bad) == "Uso: /ver <número do post>"
    audit = [(a, t, ok) for a, t, ok, _ in run(_audit())]
    assert audit[0] == ("admin", "get_post", True)
    assert ("admin", "get_post", False) in audit


# --- /aprovar_todos ---

def test_aprovar_todos_mistura_sucesso_e_falha(fresh_db, monkeypatch):
    ids = [run(_post()) for _ in range(3)]
    queued = run(_post(status="pending"))
    bot = _bot()
    _say(bot, "/pendentes")
    real = op.approve_post

    async def flaky(post_id, now=None):
        if post_id == ids[1]:
            raise op.OperatorError(f"post {post_id} não está aguardando aprovação (status: published)")
        return await real(post_id, now)

    monkeypatch.setattr(op, "approve_post", flaky)
    text = _say(bot, "/aprovar_todos")
    assert text.startswith(f"✅ 2 aprovado(s): #{ids[0]}, #{ids[2]}")
    assert f"⚠️ 1 falha(s):\n#{ids[1]}: post {ids[1]} não está aguardando" in text
    assert [run(_status(i)) for i in ids] == ["pending", "awaiting_approval", "pending"]
    assert run(_status(queued)) == "pending"
    audit = [(a, t, ok) for a, t, ok, _ in run(_audit())]
    assert audit[0] == ("admin", "list_pending_posts", True)
    assert ("admin", "approve_post", True) in audit
    assert ("admin", "approve_post", False) in audit


def test_aprovar_todos_maximo_10_e_lista_limpa(fresh_db):
    ids = [run(_post()) for _ in range(12)]
    bot = _bot()
    _say(bot, "/pendentes")
    assert _say(bot, "/aprovar_todos").startswith("✅ 10 aprovado(s)")
    assert [run(_status(i)) for i in ids].count("pending") == 10
    assert [run(_status(i)) for i in ids].count("awaiting_approval") == 2
    # Lista consumida: precisa ver de novo.
    assert _say(bot, "/aprovar_todos") == "Rode /pendentes antes e confira a lista."
    assert "aprovado" in _say(bot, f"/aprovar {ids[-1]}")


def test_aprovar_todos_ignora_post_novo_e_respeita_ttl(fresh_db):
    ids = [run(_post()) for _ in range(2)]
    bot = _bot()
    _say(bot, "/pendentes")
    novo = run(_post())
    text = _say(bot, "/aprovar_todos")
    assert f"#{ids[0]}" in text and f"#{ids[1]}" in text
    assert run(_status(novo)) == "awaiting_approval"

    ids2 = [run(_post()) for _ in range(2)]
    bot2 = _bot()
    _say(bot2, "/pendentes")
    bot2.last_listed_at = datetime.now(UTC) - timedelta(minutes=31)
    assert _say(bot2, "/aprovar_todos") == "Rode /pendentes antes e confira a lista."
    assert [run(_status(i)) for i in ids2] == ["awaiting_approval", "awaiting_approval"]


# --- auditoria / MCP ---

def test_actor_do_mcp_continua_vindo_do_ambiente(fresh_db, monkeypatch):
    monkeypatch.setenv("OPERATOR_ACTOR", "hermes-prod")
    pid = run(_post())
    run(op.audited("approve_post", {"post_id": pid}, lambda: op.approve_post(pid)))
    assert run(_audit())[0][0] == "hermes-prod"
    _say(_bot(), f"/rejeitar {pid}")
    assert run(_audit())[1][0] == "admin"


def test_ajuda_lista_comandos_novos(fresh_db):
    text = _say(_bot(), "/ajuda")
    for cmd in ("/pendentes", "/aprovar <id>", "/rejeitar <id> [motivo]", "/aprovar_todos"):
        assert cmd in text
