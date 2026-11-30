"""Migrações aplicadas sobre um banco de exemplo com o schema legado real."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, inspect, text

from models.migrations import MIGRATIONS, run_migrations

# CREATE TABLE copiados do marketing_agent.db de produção (antes das migrações).
LEGACY_SCHEMA = [
    """CREATE TABLE sentproduct (id INTEGER NOT NULL, product_name VARCHAR NOT NULL,
       virality_score INTEGER NOT NULL, sent_at DATETIME NOT NULL, PRIMARY KEY (id))""",
    """CREATE TABLE sent_product (id INTEGER NOT NULL, product_name VARCHAR NOT NULL,
       virality_score INTEGER NOT NULL, sent_at DATETIME NOT NULL, PRIMARY KEY (id))""",
    """CREATE TABLE product_performance (id INTEGER NOT NULL, product_name VARCHAR NOT NULL,
       source_url VARCHAR NOT NULL, posted_at DATETIME NOT NULL, views INTEGER NOT NULL,
       clicks INTEGER NOT NULL, orders INTEGER NOT NULL, commission_earned FLOAT NOT NULL,
       items_sold INTEGER NOT NULL, last_updated DATETIME NOT NULL, PRIMARY KEY (id))""",
    """CREATE TABLE scheduled_posts (id INTEGER NOT NULL, product_name VARCHAR NOT NULL,
       video_path VARCHAR NOT NULL, caption_file VARCHAR NOT NULL, affiliate_link VARCHAR NOT NULL,
       scheduled_time DATETIME NOT NULL, status VARCHAR NOT NULL, social_media VARCHAR NOT NULL,
       created_at DATETIME NOT NULL, posted_at DATETIME, PRIMARY KEY (id))""",
    """CREATE TABLE price_history (id INTEGER NOT NULL, product_id VARCHAR NOT NULL,
       price FLOAT NOT NULL, captured_at DATETIME NOT NULL, PRIMARY KEY (id))""",
]

T0 = "2026-04-01 10:00:00.000000"


_ENGINES = []


@pytest.fixture(autouse=True)
def _dispose_engines():
    yield
    while _ENGINES:
        _ENGINES.pop().dispose()


def _engine(path):
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    _ENGINES.append(engine)
    return engine


def make_legacy_db(path):
    engine = _engine(path)
    with engine.begin() as conn:
        for ddl in LEGACY_SCHEMA:
            conn.execute(text(ddl))
        conn.execute(text(
            "INSERT INTO sentproduct VALUES (1, 'Fone A', 80, :t), (2, 'Mouse B', 70, :t)"
        ), {"t": T0})
        conn.execute(text(
            "INSERT INTO sent_product VALUES (1, 'Fone A', 80, :t), (2, 'Teclado C', 90, :t),"
            " (3, 'Cabo D', 60, '2026-04-02 10:00:00.000000')"
        ), {"t": T0})
        conn.execute(text(
            "INSERT INTO product_performance VALUES (1, 'Fone A', 'https://shopee.com.br/a', :t,"
            " 0, 3, 1, 2.5, 1, :t)"
        ), {"t": T0})
        conn.execute(text(
            "INSERT INTO scheduled_posts VALUES"
            " (1, 'Fone A', 'videos/a.mp4', 'videos/a.txt', 'https://s.shopee.com.br/a', :t,"
            "  'published', 'shopee_video', :t, :t),"
            " (2, 'Mouse B', 'videos/b.mp4', 'videos/b.txt', 'https://s.shopee.com.br/b', :t,"
            "  'pending', 'shopee_video', :t, NULL)"
        ), {"t": T0})
        conn.execute(text("INSERT INTO price_history VALUES (1, '1001', 49.9, :t)"), {"t": T0})
    return engine


def _cols(conn, table):
    return {c["name"] for c in inspect(conn).get_columns(table)}


def test_migracao_preserva_dados_de_scheduled_posts(tmp_path):
    engine = make_legacy_db(tmp_path / "legado.db")
    with engine.begin() as conn:
        version = run_migrations(conn)
    assert version == MIGRATIONS[-1][0]
    with engine.connect() as conn:
        cols = _cols(conn, "scheduled_posts")
        assert {"caption", "image_url", "item_id"} <= cols
        assert "video_path" not in cols and "caption_file" not in cols
        rows = conn.execute(text("SELECT id, status, affiliate_link FROM scheduled_posts ORDER BY id")).all()
        assert rows == [
            (1, "published", "https://s.shopee.com.br/a"),
            (2, "cancelled", "https://s.shopee.com.br/b"),  # pending de vídeo não sai sem foto
        ]
        assert conn.execute(text("SELECT COUNT(*) FROM price_history")).scalar() == 1


def test_migracao_e_idempotente(tmp_path):
    engine = make_legacy_db(tmp_path / "legado.db")
    with engine.begin() as conn:
        run_migrations(conn)
    with engine.begin() as conn:
        run_migrations(conn)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM scheduled_posts")).scalar() == 2
        versions = conn.execute(text("SELECT version FROM schema_version")).scalars().all()
        assert versions == [m[0] for m in MIGRATIONS]


def test_banco_novo_recebe_schema_final(tmp_path):
    engine = _engine(tmp_path / "novo.db")
    with engine.begin() as conn:
        run_migrations(conn)
    with engine.connect() as conn:
        tables = set(inspect(conn).get_table_names())
        assert {"scheduled_posts", "sent_product", "price_history", "product_performance"} <= tables


def test_migracao_002_consolida_sent_product(tmp_path):
    engine = make_legacy_db(tmp_path / "legado.db")
    with engine.begin() as conn:
        run_migrations(conn)
    with engine.connect() as conn:
        assert not inspect(conn).has_table("sentproduct")
        assert {"item_id", "score", "niche"} <= _cols(conn, "sent_product")
        rows = conn.execute(text("SELECT product_name, score, item_id FROM sent_product ORDER BY product_name")).all()
        # 2 (sentproduct) + 3 (sent_product) - 1 linha idêntica ("Fone A") = 4
        assert rows == [("Cabo D", 60, None), ("Fone A", 80, None), ("Mouse B", 70, None), ("Teclado C", 90, None)]
        assert {"niche", "channel_id", "sub_ids", "price", "telegram_message_id", "sending_at"} <= _cols(
            conn, "scheduled_posts"
        )
        assert {"post_id", "niche", "channel_id"} <= _cols(conn, "product_performance")
        perf = conn.execute(
            text("SELECT product_name, clicks, orders, commission_earned FROM product_performance")
        ).all()
        assert perf == [("Fone A", 3, 1, 2.5)]
        assert inspect(conn).has_table("affiliate_conversion")


def test_schema_migrado_igual_ao_schema_novo(tmp_path):
    legado = make_legacy_db(tmp_path / "legado.db")
    novo = _engine(tmp_path / "novo.db")
    for eng in (legado, novo):
        with eng.begin() as conn:
            run_migrations(conn)
    with legado.connect() as a, novo.connect() as b:
        for table in ("sent_product", "scheduled_posts", "product_performance", "price_history"):
            assert _cols(a, table) == _cols(b, table), table


def test_dedup_por_item_id_no_banco_migrado(tmp_path):
    engine = make_legacy_db(tmp_path / "legado.db")
    with engine.begin() as conn:
        run_migrations(conn)
    from sqlalchemy.exc import IntegrityError

    with engine.begin() as conn:
        conn.execute(text("INSERT INTO sent_product (item_id, product_name, score, sent_at) VALUES ('9', 'X', 1, :t)"),
                     {"t": T0})
    with pytest.raises(IntegrityError):
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO sent_product (item_id, product_name, score, sent_at) VALUES ('9', 'Y', 1, :t)"
            ), {"t": T0})


def test_migracao_003_colunas_de_status_da_comissao(tmp_path):
    engine = make_legacy_db(tmp_path / "legado.db")
    with engine.begin() as conn:
        run_migrations(conn)
    with engine.connect() as conn:
        assert {"status", "commission_pending", "commission_completed", "commission_cancelled"} <= _cols(
            conn, "affiliate_conversion"
        )
        assert "commission_pending" in _cols(conn, "product_performance")
        # Valor legado de comissão preservado; pendente começa em 0.
        row = conn.execute(text("SELECT commission_earned, commission_pending FROM product_performance")).one()
        assert tuple(row) == (2.5, 0.0)


def test_migracao_003_em_banco_que_ja_tinha_affiliate_conversion(tmp_path):
    """Banco migrado até a 002 (ex.: o dry-run já rodou) recebe as colunas novas."""
    from models.migrations import _m001_scheduled_posts_foto, _m002_consolida_e_atribuicao

    engine = make_legacy_db(tmp_path / "legado.db")
    with engine.begin() as conn:
        _m001_scheduled_posts_foto(conn)
        _m002_consolida_e_atribuicao(conn)
        conn.execute(text(
            "CREATE TABLE affiliate_conversion (conversion_id VARCHAR PRIMARY KEY, post_id INTEGER,"
            " utm_content VARCHAR NOT NULL, orders INTEGER NOT NULL, items_sold INTEGER NOT NULL,"
            " net_commission FLOAT NOT NULL, purchase_time DATETIME, updated_at DATETIME NOT NULL)"
        ))
        conn.execute(text(
            "INSERT INTO affiliate_conversion VALUES ('1', 5, 'tg-pet-p5', 1, 1, 2.0, NULL, :t)"
        ), {"t": T0})
        conn.execute(text(
            "CREATE TABLE schema_version (version INTEGER NOT NULL PRIMARY KEY, name VARCHAR NOT NULL,"
            " applied_at DATETIME NOT NULL)"
        ))
        conn.execute(text("INSERT INTO schema_version VALUES (1, 'a', :t), (2, 'b', :t)"), {"t": T0})
    with engine.begin() as conn:
        assert run_migrations(conn) == MIGRATIONS[-1][0]
    with engine.connect() as conn:
        row = conn.execute(text(
            "SELECT net_commission, commission_pending, commission_completed FROM affiliate_conversion"
        )).one()
        assert tuple(row) == (2.0, 0.0, 0.0)


# --- robustez (relatório de testes) ---

def test_sobra_de_migracao_interrompida_nao_trava_o_banco(tmp_path):
    engine = make_legacy_db(tmp_path / "x.db")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE scheduled_posts_new (id INTEGER PRIMARY KEY)"))
    with engine.begin() as conn:
        assert run_migrations(conn) == MIGRATIONS[-1][0]
        assert not inspect(conn).has_table("scheduled_posts_new")
        assert conn.execute(text("SELECT COUNT(*) FROM scheduled_posts")).scalar() == 2


def test_migracao_que_caiu_entre_drop_e_rename_recupera_a_copia(tmp_path):
    engine = make_legacy_db(tmp_path / "x.db")
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE price_history RENAME TO price_history_new"))
    with engine.begin() as conn:
        run_migrations(conn)
        assert conn.execute(text("SELECT COUNT(*) FROM price_history")).scalar() == 1


def test_preco_nulo_no_historico_legado_e_ignorado(tmp_path):
    engine = _engine(tmp_path / "x.db")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE price_history (id INTEGER PRIMARY KEY, product_id VARCHAR NOT NULL,"
                          " price FLOAT, captured_at DATETIME NOT NULL)"))
        conn.execute(text("INSERT INTO price_history VALUES (1, '1', NULL, :t), (2, '2', 10.0, :t)"), {"t": T0})
    with engine.begin() as conn:
        run_migrations(conn)
        assert conn.execute(text("SELECT product_id FROM price_history")).scalars().all() == ["2"]


def test_lote_do_whatsapp_unico_por_nicho_e_horario(tmp_path):
    from sqlalchemy.exc import IntegrityError

    engine = make_legacy_db(tmp_path / "x.db")
    with engine.begin() as conn:
        run_migrations(conn)
    insert = text("INSERT INTO whatsapp_batch (niche, slot, status, text, item_count, created_at)"
                  " VALUES ('pet', '2026-11-28T13', 'closed', '', 0, :t)")
    with engine.begin() as conn:
        conn.execute(insert, {"t": T0})
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(insert, {"t": T0})
