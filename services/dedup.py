"""Detecção de produtos quase duplicados pelo título.

O mesmo produto costuma vir de várias lojas com títulos ligeiramente
diferentes ("Modelador De Cachos E Chapinha 2 Em 1 Mini Alisador..." e
"Modelador 2 Em 1 Mini Alisador ... Prancha Alisadora"). Comparamos o conjunto
de palavras (sem acento, pontuação e palavras vazias) pela similaridade de
Jaccard. Medido em títulos reais do dry-run (2026-11-28): o mesmo produto deu
0,56 e 0,73; produtos diferentes, até 0,19. Limite padrão: 0,5.

Guarda de modelo/variante: palavras com dígito ("128gb", "d20", "s24",
"900ml") identificam modelo ou variante. Se os dois títulos têm essas palavras
e elas diferem, são produtos diferentes, mesmo com Jaccard alto ("Galaxy S24
128GB" x "256GB" e "Smartwatch D20" x "Y68" dão 0,67).
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_STOP = frozenset({
    "de", "da", "do", "das", "dos", "e", "em", "com", "para", "por", "a", "o", "as",
    "os", "um", "uma", "no", "na", "nos", "nas", "sem", "ou",
})


_DECIMAL = re.compile(r"(\d)[,.](\d)")
# Número + unidade separados por espaço viram um token só ("128 gb" → "128gb").
_UNIT = re.compile(
    r"(\d)\s+(gb|tb|mb|kg|g|mg|ml|l|lt|litros?|cm|mm|m|w|v|mah|hz|pol|polegadas|un|pcs|pecas)\b"
)
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+[a-z]*)?")


def title_tokens(title: str) -> frozenset[str]:
    """Palavras do título sem acento, minúsculas, sem palavras vazias.

    Medidas são normalizadas: "10,1 kg" e "10.1kg" viram "10.1kg"; "128 GB" e
    "128gb" viram "128gb"; "litro(s)" vira "l".
    """
    text = unicodedata.normalize("NFKD", (title or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _DECIMAL.sub(r"\1.\2", text)
    text = _UNIT.sub(lambda m: m.group(1) + ("l" if m.group(2).startswith(("lt", "litro")) else m.group(2)), text)
    text = re.sub(r"(\d)(?:lt|litros?)\b", r"\1l", text)
    return frozenset(w for w in _TOKEN.findall(text) if w not in _STOP)


def similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def model_tokens(tokens: frozenset[str]) -> frozenset[str]:
    """Palavras com dígito: modelo, capacidade, tamanho, variante."""
    return frozenset(t for t in tokens if any(c.isdigit() for c in t))


def find_near_duplicate(
    title: str, others: Iterable[str], threshold: float
) -> tuple[str, float] | None:
    """Primeiro título de ``others`` parecido o bastante com ``title`` (e a similaridade)."""
    tokens = title_tokens(title)
    models = model_tokens(tokens)
    for other in others:
        other_tokens = title_tokens(other)
        other_models = model_tokens(other_tokens)
        if models and other_models and models != other_models:
            continue  # modelo/variante diferente: outro produto
        score = similarity(tokens, other_tokens)
        if score >= threshold:
            return other, score
    return None
