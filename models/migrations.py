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
from datetime import UTC, datetime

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


def _add_missing_columns(conn: Connection, table: str, columns: dict[str, str]) -> None:
    existing = _columns(conn, table)
    if not existing:
        return
    for name, ddl in columns.items():
        if name not in existing:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))


def _m002_consolida_e_atribuicao(conn: Connection) -> None:
    """Consolida sentproduct + sent_product e adiciona campos de atribuição.

    * ``sentproduct`` e ``sent_product`` (mesmas colunas) viram uma só
      ``sent_product``; linhas idênticas (nome + score + data) aparecem uma vez.
      ``virality_score`` vira ``score``; ``item_id`` (dedup novo) fica nulo
      nas linhas legadas, que só tinham o nome.
    * ``scheduled_posts`` e ``product_performance`` ganham nicho, canal,
      sub_ids, preço etc. (colunas novas são nulas nas linhas antigas).
    """
    old_a = _columns(conn, "sentproduct")
    old_b = _columns(conn, "sent_product")
    if old_a or "virality_score" in old_b:
        sources = []
        if old_a:
            sources.append("SELECT product_name, virality_score, sent_at FROM sentproduct")
        if old_b:
            sources.append("SELECT product_name, virality_score, sent_at FROM sent_product")
        conn.execute(text("""
            CREATE TABLE sent_product_new (
                id INTEGER NOT NULL PRIMARY KEY,
                item_id VARCHAR,
                product_name VARCHAR NOT NULL,
                score INTEGER NOT NULL DEFAULT 0,
                niche VARCHAR,
                sent_at DATETIME NOT NULL
            )
        """))
        conn.execute(text(
            "INSERT INTO sent_product_new (product_name, score, sent_at) "
            "SELECT product_name, virality_score, sent_at FROM ("
            + " UNION ".join(sources)
            + ") ORDER BY sent_at"
        ))
        if old_a:
            conn.execute(text("DROP TABLE sentproduct"))
        if old_b:
            conn.execute(text("DROP TABLE sent_product"))
        conn.execute(text("ALTER TABLE sent_product_new RENAME TO sent_product"))
        conn.execute(text("CREATE UNIQUE INDEX ix_sent_product_item_id ON sent_product (item_id)"))
        conn.execute(text("CREATE INDEX ix_sent_product_product_name ON sent_product (product_name)"))

    _add_missing_columns(conn, "scheduled_posts", {
        "shop_id": "VARCHAR",
        "niche": "VARCHAR",
        "channel_id": "VARCHAR",
        "sub_ids": "VARCHAR",
        "price": "FLOAT",
        "sending_at": "DATETIME",
        "telegram_message_id": "INTEGER",
    })
    if _columns(conn, "scheduled_posts"):
        for col in ("niche", "channel_id", "status"):
            conn.execute(text(
                f"CREATE INDEX IF NOT EXISTS ix_scheduled_posts_{col} ON scheduled_posts ({col})"
            ))

    _add_missing_columns(conn, "product_performance", {
        "post_id": "INTEGER",
        "niche": "VARCHAR",
        "channel_id": "VARCHAR",
    })
    if _columns(conn, "product_performance"):
        conn.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_product_performance_post_id"
            " ON product_performance (post_id)"
        ))
        for col in ("niche", "channel_id", "product_name"):
            conn.execute(text(
                f"CREATE INDEX IF NOT EXISTS ix_product_performance_{col} ON product_performance ({col})"
            ))


def _m003_status_da_comissao(conn: Connection) -> None:
    """Separa comissão pendente/concluída/cancelada.

    ``product_performance.commission_earned`` passa a significar só comissão
    concluída; os valores antigos (sem status) são preservados como estavam.
    """
    _add_missing_columns(conn, "affiliate_conversion", {
        "status": "VARCHAR",
        "commission_pending": "FLOAT NOT NULL DEFAULT 0",
        "commission_completed": "FLOAT NOT NULL DEFAULT 0",
        "commission_cancelled": "FLOAT NOT NULL DEFAULT 0",
    })
    _add_missing_columns(conn, "product_performance", {
        "commission_pending": "FLOAT NOT NULL DEFAULT 0",
    })


def _m004_offer_nos_posts(conn: Connection) -> None:
    """Posts ganham origem (marketplace), cupom e dados de oferta relâmpago.

    Linhas antigas: ``source='shopee'`` e ``deal_kind='regular'``. A tabela
    ``coupon`` é nova e fica a cargo do ``create_all``.
    """
    _add_missing_columns(conn, "scheduled_posts", {
        "source": "VARCHAR NOT NULL DEFAULT 'shopee'",
        "coupon_code": "VARCHAR",
        "coupon_valid_until": "DATETIME",
        "deal_kind": "VARCHAR NOT NULL DEFAULT 'regular'",
        "deal_ends_at": "DATETIME",
    })
    if _columns(conn, "scheduled_posts"):
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_scheduled_posts_deal_kind ON scheduled_posts (deal_kind)"
        ))


def _m005_destino_e_lotes(conn: Connection) -> None:
    """Posts ganham destino (telegram/whatsapp) e lote; as tabelas whatsapp_batch
    e app_state são novas (create_all). Linhas antigas: destination='telegram'."""
    _add_missing_columns(conn, "scheduled_posts", {
        "destination": "VARCHAR NOT NULL DEFAULT 'telegram'",
        "batch_id": "INTEGER",
    })
    if _columns(conn, "scheduled_posts"):
        for col in ("destination", "batch_id"):
            conn.execute(text(f"CREATE INDEX IF NOT EXISTS ix_scheduled_posts_{col} ON scheduled_posts ({col})"))


def _m007_price_history_por_dia(conn: Connection) -> None:
    """price_history passa a ter um registro por (fonte, item, dia local) com o menor preço.

    Linhas antigas viram source='shopee' (único marketplace até aqui); o dia é
    calculado no fuso TIMEZONE e, havendo várias no mesmo dia, fica a menor.
    """
    cols = _columns(conn, "price_history")
    if not cols or "day" in cols:
        return
    from zoneinfo import ZoneInfo

    from config.settings import settings

    tz = ZoneInfo(settings.timezone)
    best: dict[tuple[str, str], tuple[float, str]] = {}
    for product_id, price, captured_at in conn.execute(
        text("SELECT product_id, price, captured_at FROM price_history")
    ).all():
        captured = captured_at if isinstance(captured_at, datetime) else datetime.fromisoformat(str(captured_at))
        if captured.tzinfo is None:
            captured = captured.replace(tzinfo=UTC)
        day = captured.astimezone(tz).strftime("%Y-%m-%d")
        key = (str(product_id), day)
        stamp = captured.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")
        if price is None:
            continue  # linha legada sem preço: não vira observação
        if key not in best or float(price) < best[key][0]:
            best[key] = (float(price), stamp)

    conn.execute(text("""
        CREATE TABLE price_history_new (
            id INTEGER NOT NULL PRIMARY KEY,
            source VARCHAR NOT NULL DEFAULT 'shopee',
            product_id VARCHAR NOT NULL,
            shop_id VARCHAR,
            niche VARCHAR,
            price FLOAT NOT NULL,
            day VARCHAR NOT NULL,
            captured_at DATETIME NOT NULL,
            CONSTRAINT uq_price_history_obs UNIQUE (source, product_id, day)
        )
    """))
    for (product_id, day), (price, stamp) in sorted(best.items()):
        conn.execute(
            text(
                "INSERT INTO price_history_new (source, product_id, price, day, captured_at)"
                " VALUES ('shopee', :p, :price, :day, :at)"
            ),
            {"p": product_id, "price": price, "day": day, "at": stamp},
        )
    conn.execute(text("DROP TABLE price_history"))
    conn.execute(text("ALTER TABLE price_history_new RENAME TO price_history"))
    for col in ("source", "product_id", "day"):
        conn.execute(text(f"CREATE INDEX IF NOT EXISTS ix_price_history_{col} ON price_history ({col})"))


def _m008_ultimo_envio(conn: Connection) -> None:
    """sent_product ganha last_sent_at/last_sent_price (cooldown de republicação).

    Preenche a partir do post publicado mais recente do item; sem post
    publicado, usa sent_at. Só toca linhas ainda vazias (idempotente).
    """
    _add_missing_columns(conn, "sent_product", {"last_sent_at": "DATETIME", "last_sent_price": "FLOAT"})
    if not _columns(conn, "sent_product"):
        return
    if {"item_id", "posted_at", "price"} <= _columns(conn, "scheduled_posts"):
        conn.execute(text("""
            UPDATE sent_product SET
                last_sent_at = (SELECT MAX(p.posted_at) FROM scheduled_posts p
                                WHERE p.item_id = sent_product.item_id AND p.status = 'published'),
                last_sent_price = (SELECT p.price FROM scheduled_posts p
                                   WHERE p.item_id = sent_product.item_id AND p.status = 'published'
                                   ORDER BY p.posted_at DESC LIMIT 1)
            WHERE last_sent_at IS NULL AND item_id IS NOT NULL
        """))
    conn.execute(text("UPDATE sent_product SET last_sent_at = sent_at WHERE last_sent_at IS NULL"))


def _m009_status_cupom(conn: Connection) -> None:
    """coupon ganha status; cupons existentes ficam "active" (já valiam)."""
    _add_missing_columns(conn, "coupon", {"status": "VARCHAR NOT NULL DEFAULT 'active'"})
    if _columns(conn, "coupon"):
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_coupon_status ON coupon (status)"))


def _m010_post_de_origem(conn: Connection) -> None:
    """scheduled_posts ganha parent_post_id (item do WhatsApp → post do Telegram)."""
    _add_missing_columns(conn, "scheduled_posts", {"parent_post_id": "INTEGER"})
    if _columns(conn, "scheduled_posts"):
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_scheduled_posts_parent_post_id ON scheduled_posts (parent_post_id)"
        ))


def _m011_lote_unico_por_horario(conn: Connection) -> None:
    """whatsapp_batch: índice único (niche, slot). Duplicatas antigas mantidas, com aviso."""
    if not _columns(conn, "whatsapp_batch"):
        return
    dups = conn.execute(text(
        "SELECT COUNT(*) FROM (SELECT niche, slot FROM whatsapp_batch GROUP BY niche, slot HAVING COUNT(*) > 1)"
    )).scalar()
    if dups:
        logger.warning(f"whatsapp_batch tem {dups} (nicho, horário) repetido(s): índice único não criado")
        return
    conn.execute(text(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_whatsapp_batch_slot ON whatsapp_batch (niche, slot)"
    ))


def _m014_mensagem_do_whatsapp(conn: Connection) -> None:
    """scheduled_posts ganha wa_message_id (id da mensagem no grupo do WhatsApp)."""
    _add_missing_columns(conn, "scheduled_posts", {"wa_message_id": "VARCHAR"})


def _m016_estoque(conn: Connection) -> None:
    """scheduled_posts ganha score (o stock_candidate é tabela nova, create_all)."""
    _add_missing_columns(conn, "scheduled_posts", {"score": "INTEGER"})


def _m017_lote_no_grupo_do_whatsapp(conn: Connection) -> None:
    """scheduled_posts ganha wa_batch_id e wa_line (lote de ofertas no grupo do WhatsApp)."""
    if not _columns(conn, "scheduled_posts"):
        return  # banco novo: o create_all cria a tabela já com as colunas e o índice
    _add_missing_columns(conn, "scheduled_posts", {"wa_batch_id": "INTEGER", "wa_line": "VARCHAR NOT NULL DEFAULT ''"})
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_scheduled_posts_wa_batch_id ON scheduled_posts (wa_batch_id)"))


# Tabelas temporárias das migrações que reconstroem tabela (CREATE x_new ->
# copia -> DROP x -> RENAME). O SQLite não desfaz DDL nesse driver, então uma
# migração interrompida pode deixar a x_new para trás.
_REBUILT_TABLES = ("scheduled_posts", "sent_product", "price_history")


def _recover_interrupted(conn: Connection) -> None:
    """Limpa sobras de migração interrompida antes de tentar de novo.

    * x_new e x existem: a cópia não terminou e a x original está intacta;
      apaga a x_new e a migração roda de novo do zero;
    * só x_new existe: caiu entre o DROP e o RENAME; a x_new é a cópia
      completa e vira a x.
    """
    insp = inspect(conn)
    for table in _REBUILT_TABLES:
        temp = f"{table}_new"
        if not insp.has_table(temp):
            continue
        if insp.has_table(table):
            logger.warning(f"Migração interrompida: apagando a sobra {temp}")
            conn.execute(text(f"DROP TABLE {temp}"))
        else:
            logger.warning(f"Migração interrompida: {temp} vira {table}")
            conn.execute(text(f"ALTER TABLE {temp} RENAME TO {table}"))


MIGRATIONS: list[tuple[int, str, Callable[[Connection], None]]] = [
    (1, "scheduled_posts com foto e legenda", _m001_scheduled_posts_foto),
    (2, "consolida sent_product e adiciona atribuição", _m002_consolida_e_atribuicao),
    (3, "separa comissão pendente, concluída e cancelada", _m003_status_da_comissao),
    (4, "marketplace, cupom e oferta relâmpago nos posts", _m004_offer_nos_posts),
    (5, "destino dos posts e lotes do WhatsApp", _m005_destino_e_lotes),
    # 6: channel_pause e audit_log são tabelas novas (create_all); nada a migrar.
    (6, "pausa de canal e auditoria do operador", lambda conn: None),
    (7, "histórico de preço por fonte, item e dia", _m007_price_history_por_dia),
    (8, "último envio por produto (cooldown)", _m008_ultimo_envio),
    (9, "status de revisão dos cupons", _m009_status_cupom),
    (10, "item do WhatsApp ligado ao post de origem", _m010_post_de_origem),
    (11, "um lote do WhatsApp por nicho e horário", _m011_lote_unico_por_horario),
    # 12: ml_coupon é tabela nova (create_all); nada a migrar.
    (12, "cupons do canal oficial de afiliados do ML", lambda conn: None),
    # 13: cache de nicho por item_id é tabela nova (create_all); nada a migrar.
    (13, "cache de classificacao de nicho por item_id", lambda conn: None),
    (14, "id da mensagem no grupo do WhatsApp", _m014_mensagem_do_whatsapp),
    # 15: on_demand_request e on_demand_offer são tabelas novas (create_all); nada a migrar.
    (15, "busca e publicação sob demanda pelo operador", lambda conn: None),
    (16, "estoque de ofertas por grupo", _m016_estoque),
    (17, "lote de ofertas no grupo do WhatsApp", _m017_lote_no_grupo_do_whatsapp),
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
    _recover_interrupted(conn)
    for number, name, migrate in MIGRATIONS:
        if number <= version:
            continue
        logger.info(f"🗄️ Migração {number:03d}: {name}")
        migrate(conn)
        conn.execute(
            text("INSERT INTO schema_version (version, name, applied_at) VALUES (:v, :n, :t)"),
            {"v": number, "n": name, "t": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")},
        )
        version = number
    SQLModel.metadata.create_all(conn)
    return version
