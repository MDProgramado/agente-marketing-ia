"""Etapa 3: dedup temporal (cooldown) no lugar do bloqueio eterno."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from models.db import ScheduledPost, SentProduct
from models.migrations import run_migrations
from models.offer import Offer
from services.price_history import record_observations

NOW = datetime(2026, 11, 28, 15, 0, tzinfo=UTC)


def run(coro):
    return asyncio.run(coro)


def _node(price):
    from tests.test_agent_dry_run import NODE

    return {**NODE, "price": str(price)}


def _seed_history(price=100.0, days=(15, 13, 11, 9, 7, 5)):
    for d in days:
        offer = Offer(source="shopee", item_id="1001", title="x", image=None, link_product=None, price_now=price)
        run(record_observations([offer], now=NOW - timedelta(days=d)))


async def _sent(days_ago: int, price: float):
    async with AsyncSession(engine) as s:
        s.add(SentProduct(item_id="1001", product_name="Fone", score=90, niche="tecnologia",
                          sent_at=NOW - timedelta(days=days_ago), last_sent_at=NOW - timedelta(days=days_ago),
                          last_sent_price=price))
        await s.commit()


async def _posts():
    async with AsyncSession(engine) as s:
        return (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars().all()


def _agent(price):
    from tests.test_agent_dry_run import _make_agent

    agent, _ = _make_agent([_node(price)])
    return agent


def test_enviado_ha_3_dias_a_100_agora_80_com_queda_real_republica(fresh_db):
    _seed_history(100.0)
    run(_sent(3, 100.0))
    assert run(_agent(80).run(now=NOW)) == 1


def test_enviado_ha_3_dias_a_100_agora_95_bloqueia(fresh_db):
    _seed_history(110.0)  # 95 é queda real (>10%) contra 110, mas só 5% abaixo do último envio
    run(_sent(3, 100.0))
    assert run(_agent(95).run(now=NOW)) == 0


def test_dentro_do_cooldown_sem_queda_real_bloqueia(fresh_db):
    run(_sent(3, 100.0))  # sem histórico: não há queda real
    assert run(_agent(50).run(now=NOW)) == 0


def test_enviado_ha_20_dias_e_elegivel(fresh_db):
    run(_sent(20, 100.0))
    assert run(_agent(100).run(now=NOW)) == 1


def test_post_pendente_continua_bloqueando(fresh_db):
    assert run(_agent(100).run(now=NOW)) == 1
    _seed_history(200.0)  # mesmo com queda real enorme
    assert run(_agent(50).run(now=NOW + timedelta(hours=1))) == 0
    assert len(run(_posts())) == 1


def test_republicacao_atualiza_ultimo_envio(fresh_db):
    _seed_history(100.0)
    run(_sent(3, 100.0))
    run(_agent(80).run(now=NOW))
    # O último envio só muda quando o post sai de fato.
    from core.scheduler import SchedulerService

    post = run(_posts())[-1]
    run(SchedulerService(object())._finish(post.id, "published", 1, now=NOW))

    async def row():
        async with AsyncSession(engine) as s:
            # Registro por produto + grupo (o antigo, sem grupo, fica como estava).
            key = "1001@" + post.niche
            return (await s.execute(select(SentProduct).where(SentProduct.item_id == key))).scalars().one()

    r = run(row())
    assert r.last_sent_price == 80.0
    assert r.last_sent_at.replace(tzinfo=UTC) == NOW


# --- migração ---

def test_migracao_preenche_ultimo_envio_e_e_idempotente(tmp_path):
    from tests.test_migrations import make_legacy_db

    eng = make_legacy_db(tmp_path / "legado.db")
    try:
        with eng.begin() as conn:
            run_migrations(conn)
            # Banco já migrado até a versão anterior: sem as colunas novas de envio.
            conn.execute(text("UPDATE sent_product SET item_id = 'A' WHERE product_name = 'Fone A'"))
            conn.execute(text(
                "UPDATE scheduled_posts SET item_id = 'A', price = 59.9, posted_at = '2026-04-03 10:00:00.000000'"
                " WHERE id = 1"
            ))
        with eng.begin() as conn:
            cols = {c["name"] for c in inspect(conn).get_columns("sent_product")}
            assert {"last_sent_at", "last_sent_price"} <= cols
        # Simula a primeira vez: zera e roda a migração de novo (idempotente).
        with eng.begin() as conn:
            conn.execute(text("UPDATE sent_product SET last_sent_at = NULL, last_sent_price = NULL"))
            conn.execute(text("DELETE FROM schema_version WHERE version >= 8"))
        for _ in range(2):
            with eng.begin() as conn:
                run_migrations(conn)
        with eng.connect() as conn:
            rows = dict(conn.execute(text(
                "SELECT product_name, last_sent_price FROM sent_product ORDER BY product_name"
            )).all())
            stamps = conn.execute(text("SELECT COUNT(*) FROM sent_product WHERE last_sent_at IS NULL")).scalar()
            total = conn.execute(text("SELECT COUNT(*) FROM sent_product")).scalar()
        assert rows["Fone A"] == 59.9  # veio do post publicado
        assert stamps == 0  # quem não tem post publicado usa o sent_at
        assert total == 4  # nada apagado
    finally:
        eng.dispose()


def test_republicacao_nao_e_barrada_pelo_filtro_de_quase_duplicado(fresh_db):
    """Regressão (achada na simulação): o post anterior do MESMO item não conta como duplicado."""
    _seed_history(100.0)
    assert run(_agent(100).run(now=NOW - timedelta(days=3))) == 1  # envio original, 3 dias atrás

    async def publish():
        async with AsyncSession(engine) as s:
            for p in (await s.execute(select(ScheduledPost))).scalars():
                p.status, p.posted_at = "published", NOW - timedelta(days=3)
            await s.commit()

    run(publish())
    assert run(_agent(80).run(now=NOW)) == 1  # queda real de 20%: republica
