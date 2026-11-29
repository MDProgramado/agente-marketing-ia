"""Detecção de produtos quase duplicados pelo título.

O mesmo produto costuma vir de várias lojas com títulos ligeiramente
diferentes ("Modelador De Cachos E Chapinha 2 Em 1 Mini Alisador..." e
"Modelador 2 Em 1 Mini Alisador ... Prancha Alisadora"). Comparamos o conjunto
de palavras (sem acento, pontuação e palavras vazias) pela similaridade de
Jaccard. Medido em títulos reais do dry-run (2026-11-28): o mesmo produto deu
0,56 e 0,73; produtos diferentes, até 0,19. Limite padrão: 0,5.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_STOP = frozenset({
    "de", "da", "do", "das", "dos", "e", "em", "com", "para", "por", "a", "o", "as",
    "os", "um", "uma", "no", "na", "nos", "nas", "sem", "ou",
})


def title_tokens(title: str) -> frozenset[str]:
    text = unicodedata.normalize("NFKD", (title or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return frozenset(w for w in re.findall(r"[a-z0-9]+", text) if w not in _STOP)


def similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_near_duplicate(
    title: str, others: Iterable[str], threshold: float
) -> tuple[str, float] | None:
    """Primeiro título de ``others`` parecido o bastante com ``title`` (e a similaridade)."""
    tokens = title_tokens(title)
    for other in others:
        score = similarity(tokens, title_tokens(other))
        if score >= threshold:
            return other, score
    return None
