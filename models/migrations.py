"""Migrações simples e versionadas do banco (sem Alembic).

Cada migração é idempotente e verifica o estado real das tabelas antes de
agir, então pode rodar tanto em bancos legados quanto em bancos novos:

  * banco novo: as migrações não encontram tabelas legadas e não fazem nada;
    ``SQLModel.metadata.create_all`` cria o schema final;
  * banco legado: cada migração transforma o schema antigo preservando dados.

A versão aplicada fica em ``schema_version``. Uso:

    async with engine.begin() as conn:
        await conn.run_sync(run_migrations)
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from loguru import logger
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection
from sqlmodel import SQLModel

import models.db  # noqa: F401  (registra as tabelas no metadata)


def _columns(conn: Connection, table: str) -> set[str]:
    insp = inspect(conn)
    if not insp.has_table(table):
        return set()
    return {c["name"] for c in insp.get_columns(table)}


def _m001_scheduled_posts_foto(conn: Connection) -> None:
    """scheduled_posts: troca vídeo/arquivo de legenda por foto + legenda no banco.

    Posts legados ainda ``pending`` eram de vídeo (sem imagem): viram
    ``cancelled`` para não serem publicados sem foto.
    """
    cols = _columns(conn, "scheduled_posts")
    if "video_path" not in cols:
        return
    conn.execute(text("""
        CREATE TABLE scheduled_posts_new (
            id INTEGER NOT NULL PRIMARY KEY,
            product_name VARCHAR NOT NULL,
            item_id VARCHAR,
            image_url VARCHAR NOT NULL DEFAULT '',
            caption VARCHAR NOT NULL DEFAULT '',
            affiliate_link VARCHAR NOT NULL DEFAULT '',
            scheduled_time DATETIME NOT NULL,
            status VARCHAR NOT NULL,
            created_at DATETIME NOT NULL,
            posted_at DATETIME
        )
    """))
    conn.execute(text("""
        INSERT INTO scheduled_posts_new
            (id, product_name, item_id, image_url, caption, affiliate_link,
             scheduled_time, status, created_at, posted_at)
        SELECT id, product_name, NULL, '', '', affiliate_link, scheduled_time,
               CASE WHEN status = 'pending' THEN 'cancelled' ELSE status END,
               created_at, posted_at
        FROM scheduled_posts
    """))
    conn.execute(text("DROP TABLE scheduled_posts"))
    conn.execute(text("ALTER TABLE scheduled_posts_new RENAME TO scheduled_posts"))
    conn.execute(text("CREATE INDEX ix_scheduled_posts_item_id ON scheduled_posts (item_id)"))


MIGRATIONS: list[tuple[int, str, Callable[[Connection], None]]] = [
    (1, "scheduled_posts com foto e legenda", _m001_scheduled_posts_foto),
]


def current_version(conn: Connection) -> int:
    if not inspect(conn).has_table("schema_version"):
        return 0
    row = conn.execute(text("SELECT MAX(version) FROM schema_version")).scalar()
    return int(row or 0)


def run_migrations(conn: Connection) -> int:
    """Aplica migrações pendentes e cria tabelas ausentes. Retorna a versão final."""
    conn.execute(text(
        "CREATE TABLE IF NOT EXISTS schema_version ("
        " version INTEGER NOT NULL PRIMARY KEY, name VARCHAR NOT NULL,"
        " applied_at DATETIME NOT NULL)"
    ))
    version = current_version(conn)
    for number, name, migrate in MIGRATIONS:
        if number <= version:
            continue
        logger.info(f"🗄️ Migração {number:03d}: {name}")
        migrate(conn)
        conn.execute(
            text("INSERT INTO schema_version (version, name, applied_at) VALUES (:v, :n, :t)"),
            {"v": number, "n": name, "t": datetime.now(timezone.utc)},
        )
        version = number
    SQLModel.metadata.create_all(conn)
    return version
