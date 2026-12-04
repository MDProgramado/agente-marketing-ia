"""Configuração do leitor por variáveis de ambiente (só as dele, sem o .env do agente)."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DIR = "/data/coupons"
DEFAULT_BACKFILL = 30


class ConfigError(ValueError):
    """Variável ausente ou inválida. A mensagem cita o NOME, nunca o valor."""


@dataclass(frozen=True)
class ReaderConfig:
    api_id: int
    # repr=False: um print/log acidental da config não expõe os segredos.
    api_hash: str = field(repr=False)
    session: str = field(repr=False)
    channel_id: int | None
    base_dir: Path
    backfill: int = DEFAULT_BACKFILL


def _required(env: Mapping[str, str], name: str) -> str:
    value = (env.get(name) or "").strip()
    if not value:
        raise ConfigError(f"defina {name}")
    return value


def _int(env: Mapping[str, str], name: str) -> int:
    value = _required(env, name)
    try:
        return int(value)
    except ValueError:
        raise ConfigError(f"{name} deve ser um número inteiro") from None


def load_config(env: Mapping[str, str] | None = None, *, require_channel: bool = True) -> ReaderConfig:
    env = os.environ if env is None else env
    api_id = _int(env, "TG_API_ID")
    api_hash = _required(env, "TG_API_HASH")
    session = _required(env, "TG_SESSION")
    channel_id = _int(env, "COUPON_CHANNEL_ID") if require_channel else None
    backfill = _int(env, "COUPON_BACKFILL") if env.get("COUPON_BACKFILL") else DEFAULT_BACKFILL
    if not 0 <= backfill <= 200:
        raise ConfigError("COUPON_BACKFILL deve ficar entre 0 e 200")
    return ReaderConfig(
        api_id=api_id,
        api_hash=api_hash,
        session=session,
        channel_id=channel_id,
        base_dir=Path(env.get("COUPONS_DIR") or DEFAULT_DIR),
        backfill=backfill,
    )
