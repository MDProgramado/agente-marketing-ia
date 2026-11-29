"""Etapa 1: registro de preço de TODO resultado de busca, antes de qualquer filtro."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from config.settings import engine
from models.db import PriceHistory
from models.migrations import run_migrations
from models.offer import Offer
from services.price_history import local_day, record_observations

NOW = datetime(2026, 11, 28, 15, 0, tzinfo=UTC)  # 12:00 em São Paulo


def run(coro):
    return asyncio.run(coro)


def _offer(item_id, price, **kw):
    return Offer(source=kw.pop("source", "shopee"), item_id=item_id, title=f"Produto {item_id}",
                 image="https://cdn/x.jpg", link_product="https://shopee.com.br/p", price_now=price, **kw)


async def _rows():
    async with AsyncSession(engine) as s:
        rows = (await s.execute(select(PriceHistory).order_by(PriceHistory.product_id))).scalars().all()
        return [(r.source, r.product_id, r.day, r.price) for r in rows]


def test_dia_local_no_fuso_configurado():
    # 02:00 UTC do dia 29 ainda é dia 28 em São Paulo.
    assert local_day(datetime(2026, 11, 29, 2, tzinfo=UTC)) == "2026-11-28"


def test_um_registro_por_item_por_dia_mantendo_o_menor(fresh_db):
    run(record_observations([_offer("1", 50.0), _offer("2", 10.0)], now=NOW))
    run(record_observations([_offer("1", 45.0), _offer("2", 12.0)], now=NOW + timedelta(hours=3)))
    assert run(_rows()) == [("shopee", "1", "2026-11-28", 45.0), ("shopee", "2", "2026-11-28", 10.0)]
    # Dia seguinte: novo registro.
    run(record_observations([_offer("1", 47.0)], now=NOW + timedelta(days=1)))
    assert len(run(_rows())) == 3


def test_mesmo_item_repetido_no_lote_vira_um_registro(fresh_db):
    run(record_observations([_offer("1", 50.0), _offer("1", 40.0)], now=NOW))
    assert run(_rows()) == [("shopee", "1", "2026-11-28", 40.0)]


def test_fontes_diferentes_nao_se_misturam(fresh_db):
    run(record_observations([_offer("1", 50.0), _offer("1", 30.0, source="mercadolivre")], now=NOW))
    assert sorted(r[0] for r in run(_rows())) == ["mercadolivre", "shopee"]


def test_oferta_sem_preco_e_ignorada(fresh_db):
    assert run(record_observations([_offer("1", None)], now=NOW)) == 0
    assert run(_rows()) == []


def test_agente_registra_preco_antes_dos_filtros(fresh_db):
    from tests.test_agent_dry_run import NODE, _make_agent

    reprovado_score = {**NODE, "itemId": 1, "productName": "Fraco", "sales": 0, "ratingStar": "1",
                       "priceDiscountRate": 0, "commission": "0", "price": "10"}
    sem_imagem = {**NODE, "itemId": 2, "productName": "Sem imagem", "imageUrl": None, "price": "20"}
    agent, _ = _make_agent([reprovado_score, sem_imagem])
    assert run(agent.run()) == 0
    assert [(r[1], r[3]) for r in run(_rows())] == [("1", 10.0), ("2", 20.0)]


def test_segunda_busca_no_mesmo_dia_nao_duplica(fresh_db):
    from tests.test_agent_dry_run import NODE, _make_agent

    for price in ("60", "55", "58"):
        agent, _ = _make_agent([{**NODE, "itemId": 7, "imageUrl": None, "price": price}])
        run(agent.run())
    assert [(r[1], r[3]) for r in run(_rows())] == [("7", 55.0)]


def test_dry_run_nao_grava_observacao(fresh_db):
    from tests.test_agent_dry_run import NODE, _make_agent

    agent, _ = _make_agent([{**NODE, "imageUrl": None}])
    run(agent.run(dry_run=True))
    assert run(_rows()) == []


# --- migração ---

LEGACY_PRICE_HISTORY = """CREATE TABLE price_history (id INTEGER NOT NULL, product_id VARCHAR NOT NULL,
    price FLOAT NOT NULL, captured_at DATETIME NOT NULL, PRIMARY KEY (id))"""


def test_migracao_do_historico_agrupa_por_dia_e_e_idempotente(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'h.db').as_posix()}")
    try:
        with eng.begin() as conn:
            conn.execute(text(LEGACY_PRICE_HISTORY))
            conn.execute(text(
                "INSERT INTO price_history (id, product_id, price, captured_at) VALUES"
                " (1, '9', 50.0, '2026-11-20 12:00:00.000000'),"
                " (2, '9', 40.0, '2026-11-20 18:00:00.000000'),"   # mesmo dia local: fica o menor
                " (3, '9', 45.0, '2026-11-21 02:00:00.000000'),"   # 23:00 do dia 20 em SP
                " (4, '9', 44.0, '2026-11-22 12:00:00.000000')"
            ))
        for _ in range(2):
            with eng.begin() as conn:
                run_migrations(conn)
        with eng.connect() as conn:
            cols = {c["name"] for c in inspect(conn).get_columns("price_history")}
            assert {"source", "day", "shop_id", "niche"} <= cols
            rows = conn.execute(text(
                "SELECT source, product_id, day, price FROM price_history ORDER BY day"
            )).all()
        assert [tuple(r) for r in rows] == [("shopee", "9", "2026-11-20", 40.0), ("shopee", "9", "2026-11-22", 44.0)]
    finally:
        eng.dispose()
