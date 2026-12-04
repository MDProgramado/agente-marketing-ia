"""Cupons do canal oficial do Programa de Afiliados do ML no Telegram (parser puro).

Sem I/O e sem banco: recebe o texto de uma mensagem do canal e a hora do post
e devolve os cupons encontrados. Formato (exemplos reais nos testes):

    🎟️ CASAMELI 👉 10% OFF*
    Eletrodomésticos
    Compra mínima: R$199 | Desconto máx: R$150
    🔗 https://bit.ly/3XiHFVh

    *Válidos somente hoje, enquanto durarem os estoques, em até 90% da categoria.

Regras:
  * bloco = linha ``🎟️ CODIGO 👉 <R$X | N%> OFF[*]``; a linha seguinte é a
    categoria, se não for "Compra mínima", "Válido" nem 🔗;
  * "Compra mínima: R$X" é obrigatória (sem ela o bloco é ignorado);
    "| Desconto máx: R$Y" é opcional;
  * validade: linha "Válido ..." do próprio bloco ou, para código com "*",
    a nota "*Válidos ..." da mensagem. "somente hoje" e sem validade =
    23:59:59 do dia do post; "até DD.MM" = 23:59:59 da data (ano seguinte se
    a data já passou em relação ao post);
  * 🔗 logo depois de um bloco vale para ele e para os blocos anteriores que
    ainda não tinham link.

O desconto real só aparece no checkout do ML: qualquer preço com cupom
calculado a partir daqui é sempre uma ESTIMATIVA.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from zoneinfo import ZoneInfo

TZ = ZoneInfo("America/Sao_Paulo")
KINDS = ("pct", "fixed")
SCOPES = ("categoria", "elegiveis", "desconhecido")

# 🎟️ = U+1F39F (+ U+FE0F opcional); 👉 = U+1F449.
_HEADER_RE = re.compile(
    r"^\U0001F39F️?\s*([A-Z0-9]{3,30})\s*\U0001F449\s*"
    r"(R\$\s*\d[\d.,]*|\d+(?:[.,]\d+)?\s*%)\s*OFF\s*(\*)?\s*$"
)
_MIN_RE = re.compile(r"^Compra\s+m[ií]nima:\s*(R\$\s*\d[\d.,]*)\s*(?:\|\s*Desconto\s+m[aá]x\.?:\s*(R\$\s*\d[\d.,]*))?",
                     re.I)
_UNTIL_RE = re.compile(r"\bat[eé]\s+(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?\b", re.I)
_TODAY_RE = re.compile(r"\b(somente|s[oó])\s+hoje\b", re.I)
_LINK_RE = re.compile(r"^\U0001F517\s*(\S+)")
_NOT_CATEGORY = ("compra m", "válid", "valid", "\U0001F517", "*")


@dataclass(frozen=True)
class ParsedCoupon:
    code: str
    kind: str  # "pct" | "fixed"
    value: Decimal
    min_purchase: Decimal
    max_discount: Decimal | None
    category: str | None
    valid_until: datetime  # 23:59:59, America/Sao_Paulo
    scope: str  # "categoria" | "elegiveis" | "desconhecido"
    link: str | None


@dataclass
class _Block:
    code: str
    kind: str
    value: Decimal
    starred: bool
    category: str | None = None
    min_purchase: Decimal | None = None
    max_discount: Decimal | None = None
    validity: str | None = None
    link: str | None = None
    lines_after_header: int = 0
    extra: list[str] = field(default_factory=list)


def parse_brl(text: str) -> Decimal:
    """'R$2.299' -> 2299; 'R$1.299,90' -> 1299.90; 'R$250' -> 250. ValueError se inválido."""
    raw = re.sub(r"(?i)r\$|\s", "", text or "")
    if not raw or not re.fullmatch(r"\d[\d.,]*", raw):
        raise ValueError(f"valor em reais inválido: {text!r}")
    if "," in raw:
        raw = raw.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", raw):
        raw = raw.replace(".", "")
    try:
        return Decimal(raw)
    except InvalidOperation:
        raise ValueError(f"valor em reais inválido: {text!r}") from None


def _end_of_day(day: date) -> datetime:
    return datetime.combine(day, time(23, 59, 59), tzinfo=TZ)


def _valid_until(text: str | None, posted_day: date) -> datetime:
    if not text or _TODAY_RE.search(text):
        return _end_of_day(posted_day)
    match = _UNTIL_RE.search(text)
    if not match:
        return _end_of_day(posted_day)
    day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
    if year:
        full_year = int(year) + (2000 if len(year) == 2 else 0)
        return _end_of_day(date(full_year, month, day))
    candidate = date(posted_day.year, month, day)
    if candidate < posted_day:
        candidate = date(posted_day.year + 1, month, day)
    return _end_of_day(candidate)


def _scope(text: str | None) -> str:
    lowered = (text or "").lower()
    if "da categoria" in lowered:
        return "categoria"
    if "eleg" in lowered:  # "produtos elegíveis"
        return "elegiveis"
    return "desconhecido"


def _header(line: str) -> _Block | None:
    match = _HEADER_RE.match(line)
    if not match:
        return None
    code, raw_value, star = match.groups()
    if "%" in raw_value:
        kind = "pct"
        value = Decimal(raw_value.replace("%", "").strip().replace(",", "."))
    else:
        kind = "fixed"
        value = parse_brl(raw_value)
    if value <= 0 or (kind == "pct" and value > 100):
        return None
    return _Block(code=code, kind=kind, value=value, starred=bool(star))


def parse_coupons(text: str, posted_at: datetime) -> list[ParsedCoupon]:
    """Cupons de uma mensagem do canal. Mensagem sem 🎟️ -> []. Blocos incompletos são ignorados."""
    if posted_at.tzinfo is None:
        raise ValueError("posted_at precisa ter fuso horário")
    posted_day = posted_at.astimezone(TZ).date()

    blocks: list[_Block] = []
    current: _Block | None = None
    waiting_link: list[_Block] = []  # blocos sem link próprio desde o último 🔗
    footnote: str | None = None

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        header = _header(line)
        if header is not None or _HEADER_RE.match(line):
            if current is not None:
                waiting_link.append(current)
            current = header  # None se o cabeçalho tinha valor absurdo: bloco descartado
            if header is not None:
                blocks.append(header)
            continue
        link = _LINK_RE.match(line)
        if link:
            targets = waiting_link + ([current] if current is not None else [])
            for block in targets:
                if block.link is None:
                    block.link = link.group(1)
            waiting_link, current = [], None
            continue
        if line.startswith("*"):
            footnote = line.lstrip("*").strip()
            if current is not None:
                waiting_link.append(current)
            current = None
            continue
        if current is None:
            continue
        current.lines_after_header += 1
        minimum = _MIN_RE.match(line)
        if minimum:
            try:
                current.min_purchase = parse_brl(minimum.group(1))
                if minimum.group(2):
                    current.max_discount = parse_brl(minimum.group(2))
            except ValueError:
                current.min_purchase = None
            continue
        if line.lower().startswith(("válid", "valid")):
            current.validity = line
            continue
        if (
            current.lines_after_header == 1
            and current.category is None
            and not line.lower().startswith(_NOT_CATEGORY)
        ):
            current.category = line
            continue
        current.extra.append(line)

    coupons: list[ParsedCoupon] = []
    seen: set[str] = set()
    for block in blocks:
        if block.min_purchase is None or block.code in seen:
            continue  # incompleto (sem compra mínima) ou repetido na mesma mensagem
        seen.add(block.code)
        validity = block.validity or (footnote if block.starred else None)
        coupons.append(ParsedCoupon(
            code=block.code,
            kind=block.kind,
            value=block.value,
            min_purchase=block.min_purchase,
            max_discount=block.max_discount,
            category=block.category,
            valid_until=_valid_until(validity, posted_day),
            scope=_scope(validity),
            link=block.link,
        ))
    return coupons


def has_coupon_marker(text: str) -> bool:
    """True se a mensagem parece trazer cupom (tem 🎟️), para avisar quando o parse falha."""
    return "\U0001F39F" in (text or "")


def coupon_discount(price: Decimal, kind: str, value: Decimal, max_discount: Decimal | None) -> Decimal:
    """Desconto do cupom: % do preço limitado ao teto (se houver), ou o valor fixo."""
    if kind == "pct":
        discount = price * value / Decimal(100)
        return min(discount, max_discount) if max_discount is not None else discount
    if kind == "fixed":
        return value
    raise ValueError(f"tipo de cupom inválido: {kind!r}")


def estimated_price(
    price: Decimal | float, kind: str, value: Decimal | float, max_discount: Decimal | float | None,
) -> Decimal:
    """Preço ESTIMADO com o cupom: max(preço - desconto, 0), 2 casas, ROUND_HALF_EVEN.

    Estimativa: o desconto real só aparece no checkout do ML.
    """
    p = Decimal(str(price))
    m = Decimal(str(max_discount)) if max_discount is not None else None
    result = max(p - coupon_discount(p, kind, Decimal(str(value)), m), Decimal(0))
    return result.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
