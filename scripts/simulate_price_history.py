"""Simulação: 10 dias de preços de 3 produtos e o que o agente postaria em cada dia.

Roda o MESMO fluxo do agente (registro de preço, regra de queda real, cooldown,
legenda) com um marketplace falso, relógio controlado e um banco SQLite
temporário (apagado no fim). Não usa rede nem envia nada.

    python scripts/simulate_price_history.py

Cenários:
  * Fone:     R$ 100 por 7 dias e cai para R$ 70 no dia 8 → queda real; republica
              dentro do cooldown porque ficou >= 10% abaixo do último envio.
  * Garrafa:  R$ 50, o vendedor "infla" para R$ 70 nos dias 7-9 e volta a R$ 50
              no dia 10 → NÃO é queda real (a alta recente fica fora da referência).
  * Airfryer: aparece no dia 3 a R$ 300 e cai só 5% no dia 10 → não é queda real.
  * Mochila:  alterna R$ 120/80 (mediana 100) e no dia 10 está a R$ 85 → "queda
              de 15%" sobre a mediana, mas R$ 85 é o preço habitual (não está
              abaixo do p25 da janela) → NÃO é queda real.
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="sim_precos_"))
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{(_TMP / 'sim.db').as_posix()}"
os.environ["TELEGRAM_CHANNELS"] = '{"tecnologia": "-100simulacao"}'
os.environ.setdefault("SHOPEE_API_APP_ID", "sim")
os.environ.setdefault("SHOPEE_API_SECRET", "sim")

from loguru import logger  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlmodel import select  # noqa: E402

from config.settings import engine  # noqa: E402
from core.agent import MarketingAgent  # noqa: E402
from core.scheduler import SchedulerService  # noqa: E402
from models.db import ScheduledPost  # noqa: E402
from models.migrations import run_migrations  # noqa: E402
from models.offer import Offer  # noqa: E402
from services.caption import format_brl  # noqa: E402
from services.marketplaces.base import MarketplaceAdapter  # noqa: E402
from services.price_history import evaluate, get_observations, local_day  # noqa: E402

START = datetime(2026, 11, 1, 15, 0, tzinfo=UTC)  # 12:00 em São Paulo
DAYS = 10
PRICES: dict[str, dict[int, float]] = {
    "Fone": {d: 100.0 for d in range(1, 8)} | {8: 70.0, 9: 70.0, 10: 72.0},
    "Garrafa": {d: 50.0 for d in range(1, 7)} | {7: 70.0, 8: 70.0, 9: 70.0, 10: 50.0},
    "Airfryer": {d: 300.0 for d in range(3, 10)} | {10: 285.0},
    "Mochila": {d: (120.0 if d % 2 else 80.0) for d in range(1, 10)} | {10: 85.0},
}
TITLES = {
    "Fone": "Fone bluetooth sem fio",
    "Garrafa": "Garrafa térmica inox",
    "Airfryer": "Air fryer 4 litros",
    "Mochila": "Mochila escolar notebook",
}


class SimAdapter(MarketplaceAdapter):
    source = "shopee"

    def __init__(self) -> None:
        self.day = 1

    async def search_offers(self, keyword: str, limit: int = 20) -> list[Offer]:
        return [
            Offer(source="shopee", item_id=name, title=TITLES[name], image="https://cdn/x.jpg",
                  link_product=f"https://shopee.com.br/product/1/{name}", price_now=prices[self.day],
                  sales=20000, rating=4.9, discount_pct=40, price_ref_type="seller_discount", commission=5.0)
            for name, prices in PRICES.items() if self.day in prices
        ]

    async def get_offer(self, item_id: str, shop_id: str | None = None) -> Offer:
        raise NotImplementedError

    async def make_affiliate_link(self, offer: Offer, sub_ids: list[str]) -> str:
        return f"https://s.shopee.com.br/{offer.item_id}"


class SimCaption:
    async def generate(self, product, tone="entusiasmado"):
        return "Achado do dia!"


async def _new_posts(after_id: int) -> list[ScheduledPost]:
    async with AsyncSession(engine) as s:
        return (await s.execute(select(ScheduledPost).where(ScheduledPost.id > after_id))).scalars().all()


async def _publish_all(now: datetime) -> None:
    """Faz o papel do scheduler: tudo que ficou pendente no dia é publicado."""
    async with AsyncSession(engine) as s:
        ids = (await s.execute(select(ScheduledPost.id).where(ScheduledPost.status == "pending"))).scalars().all()
    scheduler = SchedulerService(object())  # type: ignore[arg-type]
    for pid in ids:
        await scheduler._finish(pid, "published", None, now=now)


def _price_line(caption: str) -> str:
    line = next((x for x in caption.splitlines() if x.startswith("💰")), "")
    return line.replace("<s>", "~").replace("</s>", "~").replace("<b>", "").replace("</b>", "") \
        .replace("<i>", "").replace("</i>", "")


async def main() -> None:
    logger.remove()
    async with engine.begin() as conn:
        await conn.run_sync(run_migrations)

    adapter = SimAdapter()
    agent = MarketingAgent.__new__(MarketingAgent)
    agent.marketplace = adapter
    agent.caption = SimCaption()

    last_id = 0
    print("Simulação: 10 dias, 4 produtos (canal de teste, nada é enviado)\n")
    for day in range(1, DAYS + 1):
        now = START + timedelta(days=day - 1)
        adapter.day = day
        today = local_day(now)
        offers = {o.item_id: o for o in await adapter.search_offers("")}
        # Avaliação com as observações ANTERIORES (o agente registra o dia de hoje no run).
        evals = {}
        for name, offer in offers.items():
            obs = await get_observations("shopee", name, today=today)
            evals[name] = (evaluate(offer.price_now, obs, today=today), len(obs))

        await agent.run(now=now)
        posts = {p.item_id: p for p in await _new_posts(last_id)}
        last_id = max([last_id, *(p.id for p in posts.values())])

        print(f"Dia {day:02d} ({today})")
        for name in PRICES:
            if name not in offers:
                print(f"   {name:<9} —")
                continue
            res, n = evals[name]
            price = format_brl(offers[name].price_now)
            ref = f"ref {format_brl(res.ref)}" if res.ref else "sem ref"
            drop = f", queda {res.drop_pct:.0f}%" if res.drop_pct is not None else ""
            p25 = f", p25 {format_brl(res.percentile_value)}" if res.percentile_value is not None else ""
            base = f"{n} obs, {ref}{drop}{p25}"
            if name in posts:
                kind = "QUEDA REAL" if res.is_real else "normal"
                print(f"   {name:<9} {price:>10} | POSTA ({kind}; {base}) | {_price_line(posts[name].caption)}")
            else:
                evaluated = await agent._apply_price_reference(offers[name], now)
                reason = (
                    await agent._check_memory(evaluated, now)
                    or getattr(agent, "last_skip_reason", None)
                    or "filtro"
                )
                below_p25 = res.is_real or res.drop_pct is None or res.drop_pct < 10 or res.percentile_ok
                why = "" if below_p25 else " — preço não está abaixo do p25"
                print(f"   {name:<9} {price:>10} | não posta: {reason} ({base}; real={res.is_real}{why})")
        await _publish_all(now)
        print()

    await engine.dispose()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main())
    finally:
        import shutil

        shutil.rmtree(_TMP, ignore_errors=True)
