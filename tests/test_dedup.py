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


# --- Tarefa 2: tabela de calibração (o teste falha se algum par cair do lado errado) ---

DEVEM_SER_DUPLICADOS = [
    (MODELADOR_A, MODELADOR_B),  # par real do dry-run
    (GARRAFA_A, GARRAFA_B),      # par real do dry-run
    ("Fone de Ouvido Bluetooth TWS i12 Branco", "Fone Bluetooth i12 TWS Sem Fio Branco"),
    ("Smartwatch D20 Relógio Inteligente Bluetooth Preto", "Relógio Smartwatch D20 Inteligente Bluetooth"),
    ("Air Fryer Mondial 4L Preta 1500W", "Fritadeira Air Fryer Mondial 4L 1500W Preta"),
    ("Garrafa Térmica Inox 500ml Preta", "Garrafa Térmica Inox 500ml Branca"),  # só cor: intencional
    ("Tênis Esportivo Masculino Corrida Leve Preto", "Tênis Masculino Esportivo Leve Corrida Branco"),
    ("Cabo USB Tipo C 2m Turbo Carregamento Rápido", "Cabo Tipo C USB 2 m Carregamento Rápido Turbo"),
    ("Ração Premier Pet Cães Adultos 15kg", "Ração Premier Pet Para Cães Adultos 15 kg"),
    ("Kit 3 Potes Herméticos Vidro 1,5L Tampa", "Kit 3 Potes Herméticos De Vidro 1.5 L Com Tampa"),
    ("Mouse Sem Fio Logitech M170 Cinza", "Mouse Logitech M170 Sem Fio Wireless Cinza"),
]

NAO_SAO_DUPLICADOS = [
    ("Samsung Galaxy S24 128GB Preto", "Samsung Galaxy S24 256GB Preto"),
    ("Smartwatch D20 Relógio Inteligente Bluetooth", "Smartwatch Y68 Relógio Inteligente Bluetooth"),
    ("Ração Premier Pet Cães Adultos 15kg", "Ração Premier Pet Cães Adultos 10,1kg"),
    ("Tênis Esportivo Masculino Corrida Leve 40", "Tênis Esportivo Masculino Corrida Leve 42"),
    ("Garrafa Térmica Inox 500ml Preta", "Garrafa Térmica Inox 1L Preta"),
    ("Cabo USB Tipo C 1m Turbo", "Cabo USB Tipo C 2m Turbo"),
    ("Air Fryer Mondial 4L 1500W", "Air Fryer Mondial 8L 1900W"),
    ("iPhone 13 128GB Azul", "iPhone 14 128GB Azul"),
    (LIZZE, MODELADOR_A),
    (CAMERA, MULTIMIDIA),
    ("Fone de Ouvido Bluetooth TWS i12 Branco", "Caixa de Som Bluetooth Portátil Prova d'Água"),
    ("Kit 3 Potes Herméticos Vidro 1,5L", "Kit 5 Potes Herméticos Vidro 1,5L"),
]


def test_tabela_tem_tamanho_minimo():
    assert len(DEVEM_SER_DUPLICADOS) >= 10 and len(NAO_SAO_DUPLICADOS) >= 10


def test_calibracao_duplicados():
    errados = [(a, b) for a, b in DEVEM_SER_DUPLICADOS if not find_near_duplicate(a, [b], 0.5)]
    assert errados == []


def test_calibracao_nao_duplicados():
    errados = [(a, b) for a, b in NAO_SAO_DUPLICADOS if find_near_duplicate(a, [b], 0.5)]
    assert errados == []


def test_numero_e_unidade_normalizados():
    from services.dedup import model_tokens

    assert model_tokens(title_tokens("Cabo 128 GB")) == model_tokens(title_tokens("Cabo 128gb"))
    assert model_tokens(title_tokens("Ração 10,1 kg")) == model_tokens(title_tokens("Ração 10.1kg")) == {"10.1kg"}
    assert "1.5l" in title_tokens("Pote 1,5 L")
