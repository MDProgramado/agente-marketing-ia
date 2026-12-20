"""Janela de postagem e dia local: funções puras (só datas e fuso).

Ficam fora do ``core/scheduler.py`` porque o Hermes também as usa (``core/operator.py``)
e a imagem dele copia só alguns arquivos (``hermes/Dockerfile``).
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo


def in_posting_window(now: datetime, start: int, end: int, tz: str) -> bool:
    """True se ``now`` está em [start, end) no fuso ``tz`` (aceita virar a noite)."""
    hour = now.astimezone(ZoneInfo(tz)).hour
    if start == end:
        return True
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def window_end(now: datetime, start: int, end: int, tz: str) -> datetime:
    """Fim (UTC) da janela de postagem em que ``now`` está (supõe ``now`` dentro dela).

    Janela que vira a noite (start > end) termina no dia seguinte; start == end
    (o dia todo) termina à meia-noite local.
    """
    local = now.astimezone(ZoneInfo(tz))
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    if start == end:
        return (midnight + timedelta(days=1)).astimezone(UTC)
    end_today = midnight + timedelta(hours=end)
    if start > end and local.hour >= start:
        end_today += timedelta(days=1)
    return end_today.astimezone(UTC)


def window_start(now: datetime, start: int, end: int, tz: str) -> datetime:
    """Início (UTC) da janela de postagem em que ``now`` está (supõe ``now`` dentro dela).

    Janela que vira a noite (start > end) começou no dia anterior quando ``now``
    já passou da meia-noite; start == end (o dia todo) começa à meia-noite local.
    """
    local = now.astimezone(ZoneInfo(tz))
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    if start == end:
        return midnight.astimezone(UTC)
    begin = midnight + timedelta(hours=start)
    if start > end and local.hour < end:
        begin -= timedelta(days=1)
    return begin.astimezone(UTC)


def start_of_local_day(now: datetime, tz: str) -> datetime:
    local = now.astimezone(ZoneInfo(tz))
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(UTC)
