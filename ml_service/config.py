"""Configuração do serviço isolado do Mercado Livre."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    token: str
    cdp_url: str
    min_interval_seconds: float
    max_links_per_hour: int
    page_timeout_ms: int


def _inteiro(nome: str, valor: str, minimo: int) -> int:
    try:
        numero = int(valor)
    except ValueError as exc:
        raise RuntimeError(f"{nome} deve ser inteiro") from exc
    if numero < minimo:
        raise RuntimeError(f"{nome} deve ser >= {minimo}")
    return numero


def carregar_config() -> Config:
    token = os.getenv("ML_SERVICE_TOKEN", "")
    if len(token) < 32:
        raise RuntimeError("ML_SERVICE_TOKEN obrigatório (mínimo 32 caracteres)")

    try:
        min_interval = float(os.getenv("ML_MIN_INTERVAL_SECONDS", "3"))
    except ValueError as exc:
        raise RuntimeError("ML_MIN_INTERVAL_SECONDS deve ser número") from exc
    if min_interval < 0:
        raise RuntimeError("ML_MIN_INTERVAL_SECONDS deve ser >= 0")

    return Config(
        token=token,
        cdp_url=os.getenv("CDP_URL", "http://127.0.0.1:9222"),
        min_interval_seconds=min_interval,
        max_links_per_hour=_inteiro("ML_MAX_LINKS_PER_HOUR", os.getenv("ML_MAX_LINKS_PER_HOUR", "30"), 1),
        page_timeout_ms=_inteiro("ML_PAGE_TIMEOUT_MS", os.getenv("ML_PAGE_TIMEOUT_MS", "25000"), 1),
    )
