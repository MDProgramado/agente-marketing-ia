"""Quase duplicados pelo título (títulos reais do dry-run de 2026-11-28)."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import engine
from models.db import ScheduledPost
from services.dedup import find_near_duplicate, similarity, title_tokens

MODELADOR_A = "Modelador De Cachos E Chapinha 2 Em 1 Mini Alisador Profissional Bivolt"
MODELADOR_B = "Modelador 2 Em 1 Mini Alisador Profissional Bivolt - Modelador De Cachos E Prancha Alisadora"
GARRAFA_A = "Garrafa Térmica 900ML Com Bico Com Alça Flip Tumbl Aço Inoxidável Academia Trabalho"
GARRAFA_B = "Garrafa Térmica 900ml Aço Inox Tumbler com Tampa Flip Bico e Alça Portátil para Academia Trabalho Esporte"
LIZZE = "Lizze Chapinha De Cabelo Profissional 480 Extreme"
CAMERA = "Camera D Ré Visão Noturna Colorida Automotiva 36"
MULTIMIDIA = "Multimídia Som De Carro Universal Carplay Android e IOS Tela 7 Câmera de Ré"


def test_tokens_sem_acento_pontuacao_e_palavras_vazias():
    assert title_tokens("Câmera de Ré - Visão!") == {"camera", "re", "visao"}
    assert title_tokens("") == frozenset()


def test_mesmo_produto_de_lojas_diferentes_e_duplicado():
    for a, b in ((MODELADOR_A, MODELADOR_B), (GARRAFA_A, GARRAFA_B)):
        assert similarity(title_tokens(a), title_tokens(b)) >= 0.5


def test_produtos_diferentes_nao_sao_duplicados():
    for a, b in ((LIZZE, MODELADOR_A), (CAMERA, MULTIMIDIA)):
        assert similarity(title_tokens(a), title_tokens(b)) < 0.3


def test_find_near_duplicate():
    assert find_near_duplicate(MODELADOR_B, [LIZZE, MODELADOR_A], 0.5)[0] == MODELADOR_A
    assert find_near_duplicate(LIZZE, [MODELADOR_A, CAMERA], 0.5) is None
    assert find_near_duplicate("", [""], 0.5) is None


def _node(item, name, sales=20000):
    from tests.test_agent_dry_run import NODE

    return {**NODE, "itemId": item, "productName": name, "sales": sales}


def test_ciclo_pula_quase_duplicado(fresh_db):
    from tests.test_agent_dry_run import _all, _make_agent

    agent, _ = _make_agent([_node(1, MODELADOR_A), _node(2, MODELADOR_B), _node(3, LIZZE)])
    assert asyncio.run(agent.run()) == 2
    names = sorted(p.product_name for p in asyncio.run(_all(ScheduledPost)))
    assert names == sorted([MODELADOR_A, LIZZE])


def test_ciclo_pula_quase_duplicado_de_post_recente_do_nicho(fresh_db):
    from tests.test_agent_dry_run import _all, _make_agent

    agent, _ = _make_agent([_node(2, MODELADOR_B)])

    async def seed(niche):
        async with AsyncSession(engine) as s:
            s.add(ScheduledPost(product_name=MODELADOR_A, niche=niche, channel_id="x", status="published",
                                scheduled_time=datetime.now(UTC)))
            await s.commit()

    for niche in ("tecnologia", "pet"):  # o nicho é sorteado; semeia os dois do teste
        asyncio.run(seed(niche))
    assert asyncio.run(agent.run()) == 0
    assert len(asyncio.run(_all(ScheduledPost))) == 2


def test_variantes_e_modelos_diferentes_nao_sao_duplicados():
    """Revisão: Jaccard dá 0,67 nestes pares, mas são produtos diferentes (modelo/variante)."""
    for a, b in (
        ("Samsung Galaxy S24 128GB Preto", "Samsung Galaxy S24 256GB Preto"),
        ("Smartwatch D20 Bluetooth Esportivo", "Smartwatch Y68 Bluetooth Esportivo"),
    ):
        assert find_near_duplicate(a, [b], 0.5) is None


def test_mesmo_modelo_de_lojas_diferentes_continua_duplicado():
    assert find_near_duplicate("Smartwatch D20 Bluetooth Preto", ["Smartwatch D20 Bluetooth Esportivo"], 0.5)
    assert find_near_duplicate(MODELADOR_B, [MODELADOR_A], 0.5)
    assert find_near_duplicate(GARRAFA_B, [GARRAFA_A], 0.5)
