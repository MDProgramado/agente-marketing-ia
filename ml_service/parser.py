"""Parsers puros das páginas do Mercado Livre (sem rede, navegador ou banco)."""
from __future__ import annotations

import json
import re
from typing import Any

RE_BLOCOS_JSON = re.compile(r'_n\.ctx\.s\["nr"\]\.q\("((?:[^"\\]|\\.)*)"\)')
# Strings JSON casam primeiro e são mantidas: só tokens FORA de aspas viram null.
RE_TOKENS_JS = re.compile(r'("(?:[^"\\]|\\.)*")|(?<=[:\[,])(?:u|NaN|\$\w+|@\d+)(?=[,}\]])')
RE_PORCENTAGEM = re.compile(r"(\d+)\s*%")
RE_ITEM_ID = re.compile(r"MLB-?\d+", re.IGNORECASE)
# Página de campanha (/natal, /ofertas...): array de cards direto em "polycards".
RE_POLYCARDS = re.compile(r'"polycards"\s*:\s*\[')
# Id da foto numa URL do mlstatic ("...D_Q_NP_2X_942415-MLB107106197260_022026-AB.webp").
RE_FOTO_ID = re.compile(r"(\d+-ML[AB]\d+_\d+)")

CAMPOS = (
    "item_id",
    "titulo",
    "url",
    "preco",
    "preco_anterior",
    "desconto",
    "nota",
    "vendas",
    "imagem",
    "patrocinado",
)


def _recortar_objeto(texto: str, inicio: int) -> str | None:
    profundidade, em_string, escape = 0, False, False
    for i in range(inicio, len(texto)):
        char = texto[i]
        if em_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                em_string = False
        elif char == '"':
            em_string = True
        elif char == "{":
            profundidade += 1
        elif char == "}":
            profundidade -= 1
            if profundidade == 0:
                return texto[inicio:i + 1]
    return None


def _float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _inteiro(value: Any) -> int | None:
    numero = _float(value)
    return int(numero) if numero is not None else None


def _preco_json(dados: Any) -> tuple[float | None, float | None, int | None]:
    dados = dados if isinstance(dados, dict) else {}
    atual = _float((dados.get("current_price") or {}).get("value"))
    anterior = None
    for etiqueta in dados.get("price_labels") or []:
        if not isinstance(etiqueta, dict):
            continue
        for valor in etiqueta.get("values") or []:
            if isinstance(valor, dict) and valor.get("key") == "previous_price":
                anterior = _float((valor.get("price") or {}).get("value"))

    desconto = _inteiro(dados.get("discount_pct"))
    if desconto is None:
        texto = json.dumps(dados.get("discount_polylabel") or {}, ensure_ascii=False)
        encontrado = RE_PORCENTAGEM.search(texto)
        desconto = int(encontrado.group(1)) if encontrado else None
    if desconto is None and atual is not None and anterior is not None and anterior > atual > 0:
        desconto = int((1 - atual / anterior) * 100)
    return atual, anterior, desconto


def _url_card(metadata: dict[str, Any]) -> str:
    url = metadata.get("url")
    if not isinstance(url, str) or not url.strip():
        return ""
    url = url.strip()
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    elif not url.startswith("https://"):
        url = "https://" + url
    return f"{url}{metadata.get('url_params') or ''}".split("#", 1)[0]


def _imagem_card(card: dict[str, Any]) -> str | None:
    fotos = ((card.get("pictures") or {}).get("pictures") or [])
    if not fotos or not isinstance(fotos[0], dict):
        return None
    foto_id = fotos[0].get("id")
    if not isinstance(foto_id, str) or not foto_id.strip():
        return None
    return _url_foto(foto_id.strip())


def _url_foto(foto_id: str) -> str:
    return f"https://http2.mlstatic.com/D_NQ_NP_{foto_id}-F.jpg"


def _imagem_jpg(url: str | None) -> str | None:
    """Imagem .webp do HTML vira o .jpg da mesma foto (o Telegram pode recusar webp)."""
    if not url or not url.split("?", 1)[0].lower().endswith(".webp"):
        return url
    encontrado = RE_FOTO_ID.search(url)
    return _url_foto(encontrado.group(1)) if encontrado else url


def _montar(
    item_id: Any,
    titulo: Any,
    url: Any,
    preco: Any,
    anterior: Any,
    desconto: Any,
    nota: Any,
    vendas: Any,
    imagem: Any,
    patrocinado: Any,
) -> dict[str, Any] | None:
    item = str(item_id or "").strip().upper()
    if not re.fullmatch(r"MLB\d+", item):
        return None
    titulo_limpo = str(titulo or "").strip()
    url_limpa = str(url or "").strip()
    preco_float = _float(preco)
    if not titulo_limpo or not url_limpa or preco_float is None:
        return None
    return {
        "item_id": item,
        "titulo": titulo_limpo,
        "url": url_limpa,
        "preco": preco_float,
        "preco_anterior": _float(anterior),
        "desconto": _inteiro(desconto),
        "nota": _float(nota),
        "vendas": _inteiro(vendas),
        "imagem": str(imagem).strip() if isinstance(imagem, str) and imagem.strip() else None,
        "patrocinado": patrocinado in (True, "true", "True"),
    }


def _dedup(produtos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    vistos: set[str] = set()
    unicos: list[dict[str, Any]] = []
    for produto in produtos:
        if produto["item_id"] in vistos:
            continue
        vistos.add(produto["item_id"])
        unicos.append(produto)
    return unicos


def _produto_card(card: Any) -> dict[str, Any] | None:
    """Um polycard (busca ou campanha) no formato de ``CAMPOS``; None se faltar algo."""
    if not isinstance(card, dict):
        return None
    metadata = card.get("metadata") if isinstance(card.get("metadata"), dict) else {}
    componentes = {
        componente.get("type"): componente
        for componente in card.get("components") or []
        if isinstance(componente, dict)
    }
    titulo = ((componentes.get("title") or {}).get("title") or {}).get("text")
    preco = ((componentes.get("price") or {}).get("price") or {})
    atual, anterior, desconto = _preco_json(preco)
    sinal = metadata.get("signal") if isinstance(metadata.get("signal"), dict) else {}
    return _montar(
        metadata.get("id"),
        titulo,
        _url_card(metadata),
        atual,
        anterior,
        desconto,
        sinal.get("reviews_rating"),
        sinal.get("sales"),
        _imagem_card(card),
        metadata.get("is_pad"),
    )


def extrair_produtos_json(html: str) -> list[dict[str, Any]]:
    """Extrai os polycards serializados em ``_n.ctx.s['nr'].q(...)``."""
    produtos: list[dict[str, Any]] = []
    for bloco_escapado in RE_BLOCOS_JSON.findall(html or ""):
        try:
            bloco = json.loads(f'"{bloco_escapado}"')
        except json.JSONDecodeError:
            continue
        if not isinstance(bloco, str):
            continue
        bloco = RE_TOKENS_JS.sub(lambda m: m.group(1) or "null", bloco)

        for encontrado in re.finditer(r'"polycard":\{', bloco):
            trecho = _recortar_objeto(bloco, encontrado.end() - 1)
            if not trecho:
                continue
            try:
                card = json.loads(trecho)
            except json.JSONDecodeError:
                continue
            produto = _produto_card(card)
            if produto:
                produtos.append(produto)
    return _dedup(produtos)


def extrair_produtos_campanha(html: str) -> list[dict[str, Any]]:
    """Cards de página de campanha: cada ``"polycards":[...]`` do HTML, lido como JSON.

    Os cards ficam direto no array (sem a chave ``polycard`` em volta) e não
    trazem nota nem vendas (ficam None).
    """
    produtos: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    texto = html or ""
    for encontrado in RE_POLYCARDS.finditer(texto):
        try:
            cards, _ = decoder.raw_decode(texto, encontrado.end() - 1)
        except json.JSONDecodeError:
            continue
        if not isinstance(cards, list):
            continue
        for card in cards:
            produto = _produto_card(card)
            if produto:
                produtos.append(produto)
    return _dedup(produtos)


def extrair_produtos(html: str) -> list[dict[str, Any]]:
    """Busca (``_n.ctx``), depois página de campanha (``"polycards":[``), sem repetir item.

    O HTML (``div.poly-card``) só é usado quando nenhum dos dois trouxer cards.
    """
    produtos = _dedup(extrair_produtos_json(html) + extrair_produtos_campanha(html))
    return produtos or extrair_produtos_html(html)


def _valor_money_amount(tag: Any) -> float | None:
    if tag is None:
        return None
    rotulo = tag.get("aria-label") or ""
    encontrado = re.search(r"([\d.]+)\s*reais(?:\s*com\s*(\d+)\s*centavos)?", rotulo)
    if encontrado:
        valor = float(encontrado.group(1).replace(".", ""))
        if encontrado.group(2):
            valor += int(encontrado.group(2)) / 100
        return valor
    fracao = tag.select_one(".andes-money-amount__fraction")
    if not fracao:
        return None
    valor = float(fracao.get_text(strip=True).replace(".", ""))
    centavos = tag.select_one(".andes-money-amount__cents")
    if centavos:
        valor += int(centavos.get_text(strip=True)) / 100
    return valor


def extrair_produtos_html(html: str) -> list[dict[str, Any]]:
    """Fallback para cards ``div.poly-card`` quando o JSON não está presente."""
    from bs4 import BeautifulSoup

    site = BeautifulSoup(html or "", "html.parser")
    produtos: list[dict[str, Any]] = []
    for card in site.select("div.poly-card"):
        titulo_tag = card.select_one("a.poly-component__title")
        if not titulo_tag or not titulo_tag.get("href"):
            continue
        link = str(titulo_tag["href"]).split("#", 1)[0]
        encontrado_id = RE_ITEM_ID.search(link)
        if not encontrado_id:
            continue
        item_id = re.sub(r"[^0-9]", "", encontrado_id.group(0).upper())
        atual_tag = card.select_one(".poly-price__current .andes-money-amount")
        anterior_tag = card.select_one("s.andes-money-amount, .andes-money-amount--previous")
        etiqueta = card.select_one(".andes-money-amount__discount, .poly-price__disc_label")
        percentual = RE_PORCENTAGEM.search(etiqueta.get_text()) if etiqueta else None
        imagem_tag = card.select_one("img[src*='mlstatic.com'], img[data-src*='mlstatic.com']")
        imagem = None
        if imagem_tag:
            imagem = _imagem_jpg(imagem_tag.get("src") or imagem_tag.get("data-src"))
        atual = _valor_money_amount(atual_tag)
        anterior = _valor_money_amount(anterior_tag)
        desconto = int(percentual.group(1)) if percentual else None
        if desconto is None and atual is not None and anterior is not None and anterior > atual > 0:
            desconto = int((1 - atual / anterior) * 100)
        produto = _montar(
            f"MLB{item_id}",
            titulo_tag.get_text(strip=True),
            link,
            atual,
            anterior,
            desconto,
            None,
            None,
            imagem,
            False,
        )
        if produto:
            produtos.append(produto)
    return _dedup(produtos)
