"""Mercado Livre por entrada manual (o ML não tem API de afiliado).

O admin gera o link na Barra de Afiliados / Central de Afiliados do ML e manda
ao bot:

    /ml <nicho> | <título> | <preço> | <link de afiliado> | <cupom opcional>

Campos extras opcionais, em qualquer ordem depois do link:
  * código do anúncio: ``mlb MLB123456789`` (com ou sem hífen) ou a URL do
    ANÚNCIO (contendo MLB...). Dá um id estável ao produto: links meli.la
    diferentes do mesmo produto compartilham histórico de preço e cooldown.
    Sem isso, o id de um link meli.la é um hash do próprio link;
  * cupom:  ``CODIGO até 31/12 23:59`` (validade OBRIGATÓRIA; sem ano = ano
    corrente; sem hora = 23:59; fuso TIMEZONE);
  * imagem: URL https de imagem (.jpg/.png/.webp... ou mlstatic.com), ou
    a foto junto, na mesma mensagem. URL https que não é imagem nem anúncio
    com MLB dá erro (não adivinhamos);
  * preço riscado informado: ``de 129,90``. É guardado como
    ``price_ref_type="informado_pelo_admin"`` e NUNCA aparece como "de"
    (só o histórico próprio vira "de").

Regras:
  * link precisa ser https em mercadolivre.com.br / mercadolivre.com / meli.la
    (e subdomínios), sem parâmetros de rastreio de terceiros (utm_*, af_*...);
  * o "link de afiliado" do post é o próprio link enviado: sem API, não há
    link curto nem sub_ids, então as vendas do ML não entram no conversionReport.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import parse_qsl, urlsplit
from zoneinfo import ZoneInfo

from config.niches import NICHES
from config.settings import settings
from models.offer import Offer
from services.coupons import normalize_code
from services.marketplaces.base import MarketplaceAdapter

SOURCE = "mercadolivre"
ALLOWED_HOSTS = ("mercadolivre.com.br", "mercadolivre.com", "meli.la")
_TRACKING_PREFIXES = ("utm_", "af_", "fbclid", "gclid")
_ITEM_RE = re.compile(r"MLB-?(\d{6,})", re.I)
_INFORMED_RE = re.compile(r"^de\s+(.+)$", re.I)
_MLB_FIELD_RE = re.compile(r"^mlb\s+(\S+)$", re.I)
_MLB_CODE_RE = re.compile(r"^MLB-?(\d{6,})$", re.I)
_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif")
_IMAGE_HOSTS = ("mlstatic.com",)
_COUPON_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_-]{2,29})(?:\s+(?:at[eé]|valid[oa]?\s+at[eé])?\s*(.*))?$", re.I)


class ManualEntryError(ValueError):
    """Entrada manual inválida; a mensagem vai para o admin."""


@dataclass
class ManualEntry:
    niche: str
    offer: Offer
    coupon_code: str | None = None
    coupon_valid_until: datetime | None = None
    # True quando não veio MLB (link meli.la sem código): o id é um hash do link,
    # então histórico e cooldown ficam presos a ESTE link.
    id_from_hash: bool = False


def is_image_url(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.path.lower().endswith(_IMAGE_EXT) or any(host == h or host.endswith("." + h) for h in _IMAGE_HOSTS)


def _allowed_host(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS)


def parse_price(text: str) -> float:
    """'R$ 1.234,56' | '89,90' | '89.90' | '89' → float (> 0)."""
    raw = re.sub(r"(?i)r\$|\s", "", text or "")
    if not raw or not re.fullmatch(r"[\d.,]+", raw):
        raise ManualEntryError(f"preço inválido: {text!r} (ex.: 89,90)")
    if "," in raw:
        raw = raw.replace(".", "").replace(",", ".")
    elif raw.count(".") > 1 or re.fullmatch(r"\d{1,3}(\.\d{3})+", raw):
        raw = raw.replace(".", "")
    try:
        value = float(raw)
    except ValueError:
        raise ManualEntryError(f"preço inválido: {text!r} (ex.: 89,90)") from None
    if value <= 0:
        raise ManualEntryError("preço precisa ser maior que zero")
    return round(value, 2)


def validate_link(url: str) -> str:
    """Link de afiliado do ML: https, domínio permitido, sem rastreio de terceiros."""
    url = (url or "").strip()
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or not any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS):
        raise ManualEntryError(
            "link não permitido: use o link de afiliado do Mercado Livre (https, "
            "mercadolivre.com.br ou meli.la)"
        )
    bad = [k for k, _ in parse_qsl(parts.query, keep_blank_values=True) if k.lower().startswith(_TRACKING_PREFIXES)]
    if bad:
        raise ManualEntryError(f"link com rastreio de terceiros ({', '.join(bad)}): gere o link de afiliado limpo")
    return url


def item_id_from_link(url: str) -> str:
    """MLB do anúncio quando está no link; senão um id estável derivado do link (ex.: meli.la)."""
    match = _ITEM_RE.search(url)
    if match:
        return f"MLB{match.group(1)}"
    return "link-" + hashlib.sha1(url.rstrip("/").lower().encode()).hexdigest()[:16]


def parse_validity(text: str, now: datetime) -> datetime:
    """'31/12 23:59' | '31/12/2026' | '2026-12-31T23:59' → datetime com fuso (TIMEZONE)."""
    text = (text or "").strip()
    if not text:
        raise ManualEntryError("cupom sem validade: use CODIGO até DD/MM HH:MM")
    tz = ZoneInfo(settings.timezone)
    local_now = now.astimezone(tz)
    try:
        dt = datetime.fromisoformat(text)
        return (dt if dt.tzinfo else dt.replace(tzinfo=tz)).astimezone(UTC)
    except ValueError:
        pass
    for fmt, has_year, has_time in (
        ("%d/%m/%Y %H:%M", True, True), ("%d/%m/%Y", True, False),
        ("%d/%m %H:%M", False, True), ("%d/%m", False, False),
    ):
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        year = parsed.year if has_year else local_now.year
        hour, minute = (parsed.hour, parsed.minute) if has_time else (23, 59)
        return datetime(year, parsed.month, parsed.day, hour, minute, tzinfo=tz).astimezone(UTC)
    raise ManualEntryError(f"validade do cupom inválida: {text!r} (use DD/MM HH:MM)")


def parse_ml_command(arg: str, photo_file_id: str | None = None, now: datetime | None = None) -> ManualEntry:
    """Interpreta o texto depois de /ml. Levanta ManualEntryError com mensagem clara."""
    now = now or datetime.now(UTC)
    fields = [f.strip() for f in (arg or "").split("|")]
    if len(fields) < 4 or not all(fields[:4]):
        raise ManualEntryError("formato: /ml <nicho> | <título> | <preço> | <link de afiliado> | <cupom opcional>")
    niche, title, price_text, link = fields[:4]
    niche = niche.lower()
    if niche not in NICHES:
        raise ManualEntryError(f"nicho desconhecido: {niche!r}; válidos: {', '.join(sorted(NICHES))}")
    if niche not in settings.telegram_channels:
        raise ManualEntryError(f"o nicho {niche!r} não tem canal no TELEGRAM_CHANNELS")
    if len(title) > 200:
        raise ManualEntryError("título muito longo (máximo 200 caracteres)")
    price = parse_price(price_text)
    link = validate_link(link)

    image, informed, coupon_code, coupon_until = photo_file_id, None, None, None
    explicit_id: str | None = None
    for extra in (f for f in fields[4:] if f):
        match = _MLB_FIELD_RE.match(extra)
        if match:
            code = _MLB_CODE_RE.match(match.group(1))
            if not code:
                raise ManualEntryError(f"código MLB inválido: {match.group(1)!r} (ex.: mlb MLB123456789)")
            explicit_id = f"MLB{code.group(1)}"
            continue
        if extra.lower().startswith("http"):
            if urlsplit(extra).scheme != "https":
                raise ManualEntryError("a URL precisa ser https")
            if is_image_url(extra):
                image = image or extra
            elif _allowed_host(extra) and _ITEM_RE.search(extra):
                # URL do ANÚNCIO: só dá o id; o post continua com o link de afiliado.
                explicit_id = item_id_from_link(extra)
            else:
                raise ManualEntryError(
                    f"URL não parece imagem nem anúncio com código MLB: {extra!r}. Para imagem, use um "
                    "link .jpg/.png/.webp ou do mlstatic.com; para o id, a URL do anúncio ou 'mlb MLB...'"
                )
            continue
        match = _INFORMED_RE.match(extra)
        if match:
            informed = parse_price(match.group(1))
            continue
        match = _COUPON_RE.match(extra)
        if not match:
            raise ManualEntryError(f"campo não reconhecido: {extra!r}")
        try:
            coupon_code = normalize_code(match.group(1))
        except ValueError as exc:
            raise ManualEntryError(str(exc)) from None
        coupon_until = parse_validity(match.group(2) or "", now)
        if coupon_until <= now:
            raise ManualEntryError("a validade do cupom já passou")

    if not image:
        raise ManualEntryError("falta a imagem: mande a foto junto com o comando ou uma URL https")
    item_id = explicit_id or item_id_from_link(link)
    offer = Offer(
        source=SOURCE,
        item_id=item_id,
        title=title,
        image=image,
        link_product=link,
        price_now=price,
        # Preço "de" digitado pelo admin é só registro: nunca vira "de" no post.
        price_ref=informed,
        price_ref_type="informado_pelo_admin" if informed else "none",
    )
    return ManualEntry(
        niche=niche, offer=offer, coupon_code=coupon_code, coupon_valid_until=coupon_until,
        id_from_hash=item_id.startswith("link-"),
    )


class ManualMarketplaceAdapter(MarketplaceAdapter):
    """Mercado Livre sem API: ofertas só chegam por entrada manual do admin."""

    source = SOURCE
    supports_flash = False

    async def search_offers(self, keyword: str, limit: int = 20) -> list[Offer]:
        return []  # não há busca: as ofertas vêm do /ml

    async def get_offer(self, item_id: str, shop_id: str | None = None) -> Offer:
        raise NotImplementedError("Mercado Livre sem API: use o comando /ml")

    async def make_affiliate_link(self, offer: Offer, sub_ids: list[str]) -> str:
        # Sem API de afiliado: o link é o que o admin gerou (validado no parse).
        return validate_link(offer.link_product or "")
