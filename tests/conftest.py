"""Configuração comum dos testes.

Os testes NUNCA tocam o marketing_agent.db real nem precisam do .env:
variáveis de ambiente têm prioridade sobre o .env no pydantic-settings, então
apontamos DATABASE_URL para um SQLite temporário antes de importar o app.
"""
from __future__ import annotations

import asyncio
import io
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="agente_tests_"))
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ.setdefault("OPENROUTER_API_KEY", "test-openrouter")
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123:test-token")
os.environ["TELEGRAM_CHANNELS"] = '{"tecnologia": "-100tec", "pet": "-100pet"}'
os.environ["DASHBOARD_USER"] = "admin"
os.environ["DASHBOARD_PASSWORD"] = "senha-de-teste"
os.environ["HEARTBEAT_PATH"] = ""
os.environ.setdefault("SHOPEE_API_APP_ID", "test-app")
os.environ.setdefault("SHOPEE_API_SECRET", "test-secret")
os.environ["REQUIRE_APPROVAL"] = "false"
# O .env da máquina pode estar no modo waha; os testes ligam o modo quando precisam.
os.environ["WHATSAPP_MODE"] = "fila"
os.environ["WHATSAPP_GROUPS"] = ""

import pytest  # noqa: E402
from loguru import logger  # noqa: E402
from sqlalchemy import text  # noqa: E402
from sqlmodel import SQLModel  # noqa: E402


class _CapLogLoguru:
    """Captura as mensagens do loguru (o caplog do pytest não as enxerga)."""

    def __init__(self) -> None:
        self.stream = io.StringIO()
        self._handler_id = logger.add(self.stream, format="{message}", level="INFO")

    @property
    def text(self) -> str:
        return self.stream.getvalue()

    def close(self) -> None:
        logger.remove(self._handler_id)


@pytest.fixture
def caplog_loguru():
    captura = _CapLogLoguru()
    yield captura
    captura.close()

from config.settings import engine  # noqa: E402
from models.migrations import run_migrations  # noqa: E402


async def _reset_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.drop_all)
        await conn.execute(text("DROP TABLE IF EXISTS schema_version"))
        await conn.run_sync(run_migrations)
    await engine.dispose()


@pytest.fixture
def fresh_db():
    """Banco de teste vazio com o schema final."""
    asyncio.run(_reset_db())
    yield engine
    asyncio.run(engine.dispose())


def pytest_sessionfinish(session, exitstatus):
    """Apaga o banco temporário da sessão de testes (não acumula no disco)."""
    import shutil

    asyncio.run(engine.dispose())
    shutil.rmtree(_TMP, ignore_errors=True)
