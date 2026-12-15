"""Watchdog ampliado (core/health.py) e o health_check sem repetição. Sem rede."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import engine
from core.health import problems, record_marketplace_result
from models.db import ChannelPause, Coupon, ProductPerformance, ScheduledPost, WhatsAppBatch

NOW = datetime(2026, 11, 27, 15, 0, tzinfo=UTC)


def run(coro):
    return asyncio.run(coro)


async def _add(*rows):
    async with AsyncSession(engine) as s:
        s.add_all(rows)
        await s.commit()


def _published():
    return ScheduledPost(product_name="P", channel_id="-100tec", niche="tecnologia", image_url="", caption="",
                         scheduled_time=NOW, created_at=NOW, status="published", posted_at=NOW - timedelta(hours=1))


def test_canal_pausado_ha_muito_tempo(fresh_db):
    run(_add(_published(), ChannelPause(channel_id="-100pet", paused_until=NOW + timedelta(days=5),
                                        updated_at=NOW - timedelta(hours=30))))
    assert any("Canal grupo_pet pausado" in p for p in run(problems(NOW)))


def test_pausa_recente_nao_alerta(fresh_db):
    run(_add(_published(), ChannelPause(channel_id="-100pet", paused_until=NOW + timedelta(hours=5),
                                        updated_at=NOW - timedelta(hours=1))))
    assert run(problems(NOW)) == []


def test_cupom_vencendo_em_24h(fresh_db):
    run(_add(_published(),
             Coupon(code="PET10", valid_until=NOW + timedelta(hours=5), status="active"),
             Coupon(code="LONGE", valid_until=NOW + timedelta(days=5), status="active"),
             Coupon(code="REVISAO", valid_until=NOW + timedelta(hours=5), status="pending_review")))
    found = run(problems(NOW))
    assert any("PET10" in p and "5h" in p for p in found)
    assert not any("LONGE" in p or "REVISAO" in p for p in found)


def test_lote_do_whatsapp_sem_feito(fresh_db):
    run(_add(_published(),
             WhatsAppBatch(niche="pet", slot="a", status="delivered_admin", delivered_at=NOW - timedelta(hours=13)),
             WhatsAppBatch(niche="pet", slot="b", status="delivered_admin", delivered_at=NOW - timedelta(hours=1))))
    found = run(problems(NOW))
    assert any("1 lote(s) do WhatsApp" in p for p in found)


def _perf(niche, days_ago, orders):
    return ProductPerformance(product_name="x", source_url="", niche=niche, orders=orders,
                              posted_at=NOW - timedelta(days=days_ago))


def test_queda_de_pedidos_por_nicho(fresh_db):
    base = [_perf("pet", d, 3) for d in (10, 14, 18, 22, 26, 30)]  # 18 pedidos / 4 semanas = 4,5
    base += [_perf("pet", 12, 4)]  # 22 / 4 = 5,5 por semana
    run(_add(_published(), *base, _perf("pet", 2, 1)))
    assert any("Nicho pet: 1 pedido" in p for p in run(problems(NOW)))


def test_nicho_com_pouco_volume_nao_alerta(fresh_db):
    run(_add(_published(), _perf("pet", 10, 3), _perf("pet", 20, 3)))
    assert run(problems(NOW)) == []


def test_health_check_nao_repete_o_mesmo_aviso(fresh_db, capsys):
    from scripts import health_check

    for _ in range(3):
        run(record_marketplace_result("shopee", ok=False, error="x"))
    run(health_check.main(now=NOW))
    assert "erros seguidos" in capsys.readouterr().out
    run(health_check.main(now=NOW + timedelta(hours=1)))
    assert capsys.readouterr().out == ""  # mesmo aviso, dentro do prazo
    run(health_check.main(now=NOW + timedelta(hours=7)))
    assert "erros seguidos" in capsys.readouterr().out  # lembra depois de 6 h
    run(_add(_published()))
    run(record_marketplace_result("shopee", ok=True))
    run(health_check.main(now=NOW + timedelta(hours=8)))
    assert capsys.readouterr().out == ""  # resolvido: silêncio
    for _ in range(3):
        run(record_marketplace_result("shopee", ok=False, error="x"))
    run(health_check.main(now=NOW + timedelta(hours=9)))
    assert "erros seguidos" in capsys.readouterr().out  # voltou: avisa na hora
