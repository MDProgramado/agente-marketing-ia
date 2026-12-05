"""Cupons do canal oficial do Programa de Afiliados do ML no Telegram (parser puro).

Sem I/O e sem banco: recebe o texto de uma mensagem do canal e a hora do post
e devolve os cupons encontrados. Formato típico::

    🎟️ CASAMELI 👉 10% OFF*
    Eletrodomésticos
    Compra mínima: R$199 | Desconto máx: R$150
    🔗 https://bit.ly/3XiHFVh

    *Válidos somente hoje, enquanto durarem os estoques, em até 90% da categoria.

Variações aceitas
-----------------
Cabeçalho: qualquer emoji (🎟️, 🧴, 💇...), CÓDIGO ``[A-Z0-9]{3,30}``, 👉 ou
🚨, valor (``R$250``, ``R$ 300``, ``30%``) e ``OFF``/``off``, com ``*``
opcional no fim. O resto da linha pode trazer a compra mínima
(``R$ 300 off em compras a partir de R$ 2999``).

Linhas do bloco (qualquer ordem, até o próximo cabeçalho, a próxima linha em
branco ou o 🔗 — o que vem depois deles é texto ou nota do post):
  * compra mínima: ``Compra mínima:``, ``Compra minima:``, ``Compra mín.:``,
    ``Compra mín:``, ``Compra min.:``, ``Em compras a partir de R$X``,
    ``Compras acima de R$X``; ``Sem compra mínima`` = 0;
  * desconto máximo: ``Desconto máx:``, ``Desconto máx.:``, ``Desconto max:``,
    ``Desconto máximo:``;
  * categoria: o texto antes do primeiro ``|`` numa linha de compra mínima
    (``Tech | Compra mínima: R$2.699``) ou a linha logo depois do cabeçalho,
    se for curta (até 40 caracteres) e não for nenhuma das outras nem frase
    solta (termina em ``!``, ``?``, ``:`` ou reticências). ``Variados`` = sem
    categoria;
  * validade própria (vale só para o bloco) e 🔗.

Valores em reais: formato brasileiro, com ou sem espaço depois do ``R$`` e com
ou sem ponto de milhar (``R$2.299``, ``R$ 2999``, ``R$299,90``).

Padrão do post: "compra mínima de R$1 e desconto máximo de R$500" em qualquer
linha vale para os blocos sem os próprios valores. Sem mínimo nenhum = 0.

Validade: ``somente hoje``, ``até hoje``, ``somente em DD.MM``,
``somente até DD.MM``, ``até DD.MM``, ``até DD.MM.AA``, ``até DD.MM.AAAA``.
DD.MM sem ano antes do post = ano seguinte; ``AA`` = 20AA. Fim do dia
23:59:59 em America/Sao_Paulo. Sem validade = fim do dia do post.
  * linha de validade DENTRO do bloco vale só para ele;
  * nota FORA de bloco (depois de linha em branco ou de 🔗, ou com prefixo
    ``*``, ``>`` ou espaços): com ``*``, vale para os blocos com ``*`` ainda sem
    validade; sem ``*``, para os blocos anteriores a ela (desde a nota
    anterior) ainda sem validade. Se o post também tem nota com ``*``, a nota
    sem ``*`` não pega os blocos com ``*``.

Escopo: "da categoria", "das respectivas categorias", "do site" ->
``categoria``; "produtos/itens elegíveis" -> ``elegiveis``; senão
``desconhecido``.

Link: um 🔗 vale para todos os blocos desde o último 🔗 que ainda não têm link
(mesmo com texto solto no meio). 🔗 sem bloco pendente é ignorado. Só links
https do bit.ly ou do ML; link inválido é ignorado e não consome os blocos.

Aviso: ``suspicious`` lista as linhas que PARECEM cabeçalho (emoji + CÓDIGO +
👉/🚨) e não viraram cupom. 🎟️ solto no texto não conta.

Nada aqui levanta exceção por causa do texto. O desconto real só aparece no
checkout do ML: qualquer preço com cupom calculado daqui é ESTIMATIVA.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

TZ = ZoneInfo("America/Sao_Paulo")
KINDS = ("pct", "fixed")
SCOPES = ("categoria", "elegiveis", "desconhecido")
CATEGORY_MAX_CHARS = 40
# Os mesmos hosts que o ml_service aceita em GET /lista (ml_service/urls.py).
LINK_HOSTS = ("bit.ly", "mercadolivre.com.br", "mercadolivre.com")

_MONEY = r"R\$\s*\d[\d.,]*"
# Prefixo de emoji: um ou mais caracteres que não são letra/dígito/espaço
# (nem ">", "*", "|", que marcam nota ou separador).
_EMOJI = r"[^\w\s>*|]+"
_ARROW = r"(?:\U0001F449|\U0001F6A8)"  # 👉 ou 🚨
_HEADER_RE = re.compile(
    rf"^{_EMOJI}\s*([A-Z0-9]{{3,30}})\s*{_ARROW}\s*({_MONEY}|\d+(?:[.,]\d+)?\s*%)\s*(?i:off)\b(.*)$"
)
_HEADER_LIKE_RE = re.compile(rf"^{_EMOJI}\s*[A-Z0-9]{{3,30}}\s*{_ARROW}")
_MIN_RES = (
    re.compile(rf"compras?\s+m[ií]n(?:ima)?\.?\s*:\s*({_MONEY})", re.I),
    re.compile(rf"compras?\s+a\s+partir\s+de\s+({_MONEY})", re.I),
    re.compile(rf"compras?\s+acima\s+de\s+({_MONEY})", re.I),
)
_NO_MIN_RE = re.compile(r"sem\s+compra\s+m[ií]n", re.I)
_MAX_RE = re.compile(rf"desconto\s+m[aá]x(?:imo)?\.?\s*:\s*({_MONEY})", re.I)
_POST_MIN_RE = re.compile(rf"compra\s+m[ií]nima\s+de\s+({_MONEY})", re.I)
_POST_MAX_RE = re.compile(rf"desconto\s+m[aá]ximo\s+de\s+({_MONEY})", re.I)
_TODAY_RE = re.compile(r"\b(?:somente|s[oó]|at[eé])\s+hoje\b", re.I)
_DATE_RE = re.compile(r"\b(?:at[eé]|em)\s+(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?\b", re.I)
_VALID_WORD_RE = re.compile(r"^v[aá]lid", re.I)
_LINK_RE = re.compile(r"^\U0001F517️?\s*(\S+)")
_NO_CATEGORY = ("variados",)


@dataclass(frozen=True)
class ParsedCoupon:
    code: str
    kind: str  # "pct" | "fixed"
    value: Decimal
    min_purchase: Decimal  # 0 = sem compra mínima
    max_discount: Decimal | None
    category: str | None
    valid_until: datetime  # 23:59:59, America/Sao_Paulo
    scope: str  # "categoria" | "elegiveis" | "desconhecido"
    link: str | None


@dataclass(frozen=True)
class ParseResult:
    coupons: list[ParsedCoupon]
    # Linhas com cara de cabeçalho de cupom que não viraram cupom (avisar o admin).
    suspicious: list[str]


@dataclass
class _Block:
    header: str
    code: str
    kind: str
    value: Decimal
    starred: bool
    category: str | None = None
    category_set: bool = False
    min_purchase: Decimal | None = None
    max_discount: Decimal | None = None
    validity: str | None = None
    link: str | None = None
    lines_after_header: int = 0
    texts: list[str] = field(default_factory=list)


def parse_brl(text: str) -> Decimal:
    """'R$2.299' -> 2299; 'R$1.299,90' -> 1299.90; 'R$250' -> 250. ValueError se inválido.

    Recusa o que é ambíguo ou malformado ('R$1.2.3', 'R$1,000.50' em formato
    americano) em vez de adivinhar um valor errado.
    """
    raw = re.sub(r"(?i)r\$|\s", "", text or "")
    if re.fullmatch(r"\d+", raw):
        pass
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw):
        raw = raw.replace(".", "")
    elif re.fullmatch(r"(?:\d{1,3}(?:\.\d{3})+|\d+),\d{1,2}", raw):
        raw = raw.replace(".", "").replace(",", ".")
    elif not re.fullmatch(r"\d+\.\d{1,2}", raw):
        raise ValueError(f"valor em reais inválido: {text!r}")
    try:
        return Decimal(raw)
    except InvalidOperation:
        raise ValueError(f"valor em reais inválido: {text!r}") from None


def _money(text: str) -> Decimal | None:
    """Valor em reais de um trecho capturado (pontuação final de frase removida), ou None."""
    try:
        return parse_brl(text.rstrip(".,"))
    except ValueError:
        return None


def _end_of_day(day: date) -> datetime:
    return datetime.combine(day, time(23, 59, 59), tzinfo=TZ)


def _is_validity(text: str) -> bool:
    return bool(_VALID_WORD_RE.match(text) or _TODAY_RE.search(text) or _DATE_RE.search(text))


def _valid_until(text: str | None, posted_day: date) -> datetime | None:
    """Fim da validade; None se a data é impossível (o bloco é descartado)."""
    if not text or _TODAY_RE.search(text):
        return _end_of_day(posted_day)
    match = _DATE_RE.search(text)
    if not match:
        return _end_of_day(posted_day)
    day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
    try:
        if year:
            full_year = int(year) + (2000 if len(year) == 2 else 0)
            return _end_of_day(date(full_year, month, day))
        candidate = date(posted_day.year, month, day)
        if candidate < posted_day:
            candidate = date(posted_day.year + 1, month, day)
    except ValueError:
        return None
    return _end_of_day(candidate)


def _scope(text: str) -> str:
    lowered = text.lower()
    if any(k in lowered for k in ("da categoria", "respectivas categorias", "do site")):
        return "categoria"
    if "eleg" in lowered:  # "produtos elegíveis", "itens elegíveis"
        return "elegiveis"
    return "desconhecido"


def valid_link(url: str) -> str | None:
    """O link se for https do bit.ly ou do ML (sem usuário/porta); senão None."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or parts.username or parts.password or port is not None:
        return None
    if not any(host == h or host.endswith("." + h) for h in LINK_HOSTS):
        return None
    return url


def _header(line: str) -> _Block | None:
    match = _HEADER_RE.match(line)
    if not match:
        return None
    code, raw_value, rest = match.groups()
    if "%" in raw_value:
        kind = "pct"
        try:
            value = Decimal(raw_value.replace("%", "").strip().replace(",", "."))
        except InvalidOperation:
            return None
    else:
        kind = "fixed"
        value = _money(raw_value)
        if value is None:
            return None
    if value <= 0 or (kind == "pct" and value > 100):
        return None
    rest = rest.strip()
    starred = rest.endswith("*")
    block = _Block(header=line, code=code, kind=kind, value=value, starred=starred)
    if rest.rstrip("*").strip():
        _read_amounts(block, rest.rstrip("*"))
    return block


def _read_amounts(block: _Block, text: str) -> bool:
    """Compra mínima / desconto máximo de um trecho. True se achou algum."""
    found = False
    if _NO_MIN_RE.search(text):
        block.min_purchase = Decimal(0)
        found = True
    else:
        for regex in _MIN_RES:
            match = regex.search(text)
            if match and (value := _money(match.group(1))) is not None:
                block.min_purchase = value
                found = True
                break
    match = _MAX_RE.search(text)
    if match and (value := _money(match.group(1))) is not None:
        block.max_discount = value
        found = True
    return found


def _looks_like_amount(text: str) -> bool:
    return bool(_NO_MIN_RE.search(text) or _MAX_RE.search(text) or any(r.search(text) for r in _MIN_RES))


def _set_category(block: _Block, text: str) -> None:
    block.category_set = True
    cleaned = text.strip()
    block.category = None if cleaned.lower() in _NO_CATEGORY else cleaned


def _looks_like_category(text: str) -> bool:
    """Linha curta de categoria ("Beleza", "Casa & Decor"); frase solta não conta."""
    if not text or len(text) > CATEGORY_MAX_CHARS or "http" in text.lower() or "R$" in text:
        return False
    if text.endswith(("!", "?", ":", "...", "…")) or not re.search(r"[A-Za-zÀ-ÿ]", text):
        return False
    return not (_is_validity(text) or _looks_like_amount(text) or _HEADER_LIKE_RE.match(text))


def _block_line(block: _Block, content: str) -> None:
    block.lines_after_header += 1
    block.texts.append(content)
    if _looks_like_amount(content):
        _read_amounts(block, content)
        first = content.split("|", 1)[0].strip()
        if "|" in content and not block.category_set and not _looks_like_amount(first) and not _is_validity(first):
            _set_category(block, first)
        return
    if _is_validity(content):
        if block.validity is None:
            block.validity = content
        return
    if block.lines_after_header == 1 and not block.category_set and _looks_like_category(content):
        _set_category(block, content)


def _note_content(line: str) -> str:
    return line.strip().lstrip(">").strip()


def parse_message(text: str, posted_at: datetime) -> ParseResult:
    """Cupons de uma mensagem do canal e as linhas com cara de cupom que não viraram cupom."""
    if posted_at.tzinfo is None:
        raise ValueError("posted_at precisa ter fuso horário")
    posted_day = posted_at.astimezone(TZ).date()
    text = text or ""
    raw_lines = text.splitlines()

    post_min = _POST_MIN_RE.search(text)
    post_max = _POST_MAX_RE.search(text)
    default_min = _money(post_min.group(1)) if post_min else None
    default_max = _money(post_max.group(1)) if post_max else None
    has_star_note = any(
        _note_content(line).startswith("*") and _is_validity(_note_content(line).lstrip("*").strip())
        for line in raw_lines
    )

    blocks: list[_Block] = []
    suspicious: list[str] = []
    current: _Block | None = None
    since_note: list[_Block] = []
    pending_link: list[_Block] = []
    star_notes: list[str] = []

    for raw in raw_lines:
        stripped = raw.strip()
        if not stripped:
            current = None  # linha em branco fecha o bloco
            continue
        indented = raw[:1].isspace()
        content, quoted, star = stripped, False, False
        if content.startswith(">"):
            content, quoted = content.lstrip(">").strip(), True
        if content.startswith("*"):
            content, star = content.lstrip("*").strip(), True

        header = _header(stripped)
        if header is not None:
            blocks.append(header)
            since_note.append(header)
            pending_link.append(header)
            current = header
            continue
        if _HEADER_LIKE_RE.match(stripped):
            suspicious.append(stripped)
            current = None  # as linhas seguintes eram desse cupom que não leu
            continue

        link = _LINK_RE.match(content)
        if link:
            url = valid_link(link.group(1))
            if url and pending_link:
                for block in pending_link:
                    if block.link is None:
                        block.link = url
                pending_link = []
            current = None  # 🔗 fecha o bloco: o que vem depois é nota do post
            continue

        is_note = _is_validity(content) and (current is None or star or quoted or indented)
        if is_note:
            if star:
                star_notes.append(content)
                targets = [b for b in blocks if b.starred and b.validity is None]
            else:
                targets = [b for b in since_note if b.validity is None and not (has_star_note and b.starred)]
                since_note = []
            for block in targets:
                block.validity = content
            current = None
            continue
        if current is not None:
            _block_line(current, content)

    coupons: list[ParsedCoupon] = []
    seen: set[tuple[str, datetime]] = set()
    for block in blocks:
        if block.validity is None and block.starred and star_notes:
            block.validity = star_notes[-1]
        valid_until = _valid_until(block.validity, posted_day)
        if valid_until is None:
            suspicious.append(block.header)  # data impossível: só este bloco cai
            continue
        if (block.code, valid_until) in seen:
            continue  # repetido na mesma mensagem
        seen.add((block.code, valid_until))
        minimum = block.min_purchase if block.min_purchase is not None else default_min
        maximum = block.max_discount if block.max_discount is not None else default_max
        coupons.append(ParsedCoupon(
            code=block.code,
            kind=block.kind,
            value=block.value,
            min_purchase=minimum if minimum is not None else Decimal(0),
            max_discount=maximum,
            category=block.category,
            valid_until=valid_until,
            scope=_scope(" ".join([block.validity or "", *block.texts])),
            link=block.link,
        ))
    return ParseResult(coupons=coupons, suspicious=suspicious)


def has_coupon_header(text: str) -> bool:
    """True se alguma linha tem cara de cabeçalho de cupom (emoji + CÓDIGO + 👉/🚨)."""
    return any(_HEADER_LIKE_RE.match(line.strip()) for line in (text or "").splitlines())


def parse_coupons(text: str, posted_at: datetime) -> list[ParsedCoupon]:
    """Só os cupons da mensagem (ver ``parse_message``)."""
    return parse_message(text, posted_at).coupons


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
