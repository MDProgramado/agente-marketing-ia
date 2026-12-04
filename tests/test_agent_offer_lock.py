"""_process_offer em série: tarefas paralelas não sobrescrevem last_post_id/last_skip_reason."""
from __future__ import annotations

import asyncio

from tests.test_agent_dry_run import NODE, _make_agent


def test_processamento_de_ofertas_em_paralelo_fica_em_serie():
    agent, _ = _make_agent([NODE])
    running = 0
    peak = 0

    async def fake_unlocked(offer, niche, **_kwargs):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        agent.last_post_id = offer
        await asyncio.sleep(0.01)  # ponto de troca de tarefa no meio do processamento
        running -= 1
        return True

    agent._process_offer_unlocked = fake_unlocked

    async def caller(post_id):
        await agent._process_offer(post_id, "tecnologia")
        return agent.last_post_id  # lido sem await depois da chamada, como no /ml

    async def go():
        return await asyncio.gather(*(caller(i) for i in range(5)))

    assert asyncio.run(go()) == [0, 1, 2, 3, 4]
    assert peak == 1


def test_lock_novo_em_outro_event_loop():
    agent, _ = _make_agent([NODE])

    async def lock():
        return agent._offer_lock()

    first = asyncio.run(lock())
    second = asyncio.run(lock())
    assert first is not second
