"""Scheduler: idempotência, recuperação após restart, limites por canal."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import core.scheduler as sched_mod
from config.settings import engine
from core.scheduler import SchedulerService, in_posting_window, start_of_local_day
from models.db import ScheduledPost
from services.telegram import TelegramError

TEC = "-100tec"
PET = "-100pet"
# 15:00 UTC = 12:00 em São Paulo (dentro da janela padrão 8–22).
NOON_SP = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)


class FakeTelegram:
    def __init__(self, fail: Exception | None = None, delay: float = 0):
        self.sent: list[tuple[str, str]] = []
        self.fail = fail
        self.delay = delay

    async def send_photo(self, chat_id, photo_url, caption):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise self.fail
        self.sent.append((chat_id, caption))
        return 1000 + len(self.sent)

    async def send_message(self, chat_id, text):
        return await self.send_photo(chat_id, "", text)


async def _add(channel=TEC, status="pending", created=NOON_SP, sending_at=None, name="P"):
    async with AsyncSession(engine) as s:
        post = ScheduledPost(
            product_name=name, channel_id=channel, niche="tecnologia", image_url="https://cdn/x.jpg",
            caption=f"legenda {name}", affiliate_link="https://s.shopee.com.br/x",
            scheduled_time=created, created_at=created, status=status, sending_at=sending_at,
        )
        s.add(post)
        await s.commit()
        await s.refresh(post)
        return post.id


async def _statuses():
    async with AsyncSession(engine) as s:
        rows = (await s.execute(select(ScheduledPost).order_by(ScheduledPost.id))).scalars().all()
        return [(r.id, r.status) for r in rows]


def _run(coro):
    return asyncio.run(coro)


def test_publica_e_grava_message_id(fresh_db):
    pid = _run(_add())
    tg = FakeTelegram()
    assert _run(SchedulerService(tg).process_pending_posts(NOON_SP)) == 1
    assert tg.sent == [(TEC, "legenda P")]

    async def get():
        async with AsyncSession(engine) as s:
            return await s.get(ScheduledPost, pid)

    post = _run(get())
    assert post.status == "published"
    assert post.telegram_message_id == 1001
    assert post.posted_at is not None


def test_dois_workers_simultaneos_enviam_uma_vez(fresh_db):
    _run(_add())
    tg = FakeTelegram(delay=0.05)

    async def both():
        a, b = SchedulerService(tg), SchedulerService(tg)
        return await asyncio.gather(a.process_pending_posts(NOON_SP), b.process_pending_posts(NOON_SP))

    assert sum(_run(both())) == 1
    assert len(tg.sent) == 1


def test_rodar_de_novo_nao_reenvia(fresh_db):
    _run(_add())
    tg = FakeTelegram()
    svc = SchedulerService(tg)
    _run(svc.process_pending_posts(NOON_SP))
    _run(svc.process_pending_posts(NOON_SP + timedelta(hours=3)))
    assert len(tg.sent) == 1


def test_restart_com_post_em_sending_nao_reenvia(fresh_db):
    pid = _run(_add(status="sending", sending_at=NOON_SP))
    tg = FakeTelegram()
    svc = SchedulerService(tg)
    assert _run(svc.recover_interrupted()) == 1
    _run(svc.process_pending_posts(NOON_SP + timedelta(hours=2)))
    assert tg.sent == []
    assert _run(_statuses()) == [(pid, "unknown")]


def test_falha_certa_vira_failed_e_incerta_vira_unknown(fresh_db):
    a = _run(_add(channel=TEC))
    _run(SchedulerService(FakeTelegram(fail=TelegramError("chat not found"))).process_pending_posts(NOON_SP))
    b = _run(_add(channel=PET))
    _run(SchedulerService(FakeTelegram(fail=TelegramError("timeout", uncertain=True))).process_pending_posts(
        NOON_SP
    ))
    assert _run(_statuses()) == [(a, "failed"), (b, "unknown")]


def test_intervalo_minimo_entre_posts_no_mesmo_canal(fresh_db, monkeypatch):
    monkeypatch.setattr(sched_mod.settings, "min_minutes_between_posts", 60)
    _run(_add(name="A"))
    _run(_add(name="B"))
    tg = FakeTelegram()
    svc = SchedulerService(tg)
    assert _run(svc.process_pending_posts(NOON_SP)) == 1
    assert _run(svc.process_pending_posts(NOON_SP + timedelta(minutes=30))) == 0
    assert _run(svc.process_pending_posts(NOON_SP + timedelta(minutes=61))) == 1
    assert [c for _, c in tg.sent] == ["legenda A", "legenda B"]


def test_canais_diferentes_nao_competem(fresh_db):
    _run(_add(channel=TEC))
    _run(_add(channel=PET))
    tg = FakeTelegram()
    assert _run(SchedulerService(tg).process_pending_posts(NOON_SP)) == 2
    assert sorted(c for c, _ in tg.sent) == sorted([TEC, PET])


def test_limite_diario_por_canal(fresh_db, monkeypatch):
    monkeypatch.setattr(sched_mod.settings, "max_posts_per_channel_per_day", 2)
    monkeypatch.setattr(sched_mod.settings, "min_minutes_between_posts", 0)
    for i in range(3):
        _run(_add(name=str(i)))
    tg = FakeTelegram()
    svc = SchedulerService(tg)
    for minutes in (0, 10, 20):
        _run(svc.process_pending_posts(NOON_SP + timedelta(minutes=minutes)))
    assert len(tg.sent) == 2
    # No dia seguinte (12:00 SP), volta a publicar. pending_ttl alto para não expirar.
    monkeypatch.setattr(sched_mod.settings, "pending_ttl_hours", 48)
    _run(svc.process_pending_posts(NOON_SP + timedelta(days=1)))
    assert len(tg.sent) == 3


def test_fora_da_janela_nao_publica(fresh_db):
    _run(_add(created=NOON_SP - timedelta(hours=14)))
    tg = FakeTelegram()
    # 06:00 UTC = 03:00 em São Paulo
    assert _run(SchedulerService(tg).process_pending_posts(datetime(2026, 11, 27, 6, tzinfo=timezone.utc))) == 0
    assert tg.sent == []


def test_pendente_antigo_expira(fresh_db):
    pid = _run(_add(created=NOON_SP - timedelta(hours=30)))
    _run(SchedulerService(FakeTelegram()).process_pending_posts(NOON_SP))
    assert _run(_statuses()) == [(pid, "expired")]


def test_canal_fora_da_config_nao_recebe(fresh_db):
    _run(_add(channel="-100desconhecido"))
    tg = FakeTelegram()
    assert _run(SchedulerService(tg).process_pending_posts(NOON_SP)) == 0
    assert tg.sent == []


@pytest.mark.parametrize(
    ("hour_utc", "start", "end", "expected"),
    [(15, 8, 22, True), (10, 8, 22, False), (1, 8, 22, False), (1, 20, 2, True), (14, 20, 2, False), (3, 0, 0, True)],
)
def test_janela(hour_utc, start, end, expected):
    now = datetime(2026, 11, 27, hour_utc, tzinfo=timezone.utc)
    assert in_posting_window(now, start, end, "America/Sao_Paulo") is expected


def test_inicio_do_dia_local():
    # 02:00 UTC do dia 28 ainda é dia 27 em São Paulo (UTC-3).
    assert start_of_local_day(datetime(2026, 11, 28, 2, tzinfo=timezone.utc), "America/Sao_Paulo") == datetime(
        2026, 11, 27, 3, tzinfo=timezone.utc
    )


def test_heartbeat(tmp_path, monkeypatch):
    path = tmp_path / "sub" / "hb"
    monkeypatch.setattr(sched_mod.settings, "heartbeat_path", str(path))
    SchedulerService.write_heartbeat()
    assert path.exists()
