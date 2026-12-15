"""URLs do Mercado Livre e validação de links de anúncio."""
from __future__ import annotations

import re
import unicodedata
from urllib.parse import quote, urlencode, urlsplit

URL_OFERTAS = "https://www.mercadolivre.com.br/ofertas"
ITENS_POR_PAGINA = 50

TIPOS_OFERTA = {
    "todas": {},
    "relampago": {"container_id": "MLB1599405-1", "promotion_type": "lightning"},
    "imbativeis": {"container_id": "MLB1298579-1", "deal_ids": "MLB1298579"},
}

CATEGORIAS_ML = {
    "acessorios para veiculos": "MLB5672",
    "agro": "MLB271599",
    "alimentos e bebidas": "MLB1403",
    "antiguidades e colecoes": "MLB1367",
    "arte papelaria e armarinho": "MLB1368",
    "bebes": "MLB1384",
    "beleza e cuidado pessoal": "MLB1246",
    "brinquedos e hobbies": "MLB1132",
    "calcados roupas e bolsas": "MLB1430",
    "casa moveis e decoracao": "MLB1574",
    "celulares e telefones": "MLB1051",
    "construcao": "MLB1500",
    "cameras e acessorios": "MLB1039",
    "eletrodomesticos": "MLB5726",
    "eletronicos audio e video": "MLB1000",
    "esportes e fitness": "MLB1276",
    "ferramentas": "MLB263532",
    "festas e lembrancinhas": "MLB12404",
    "games": "MLB1144",
    "industria e comercio": "MLB1499",
    "informatica": "MLB1648",
    "instrumentos musicais": "MLB1182",
    "joias e relogios": "MLB3937",
    "livros revistas e comics": "MLB3025",
    "mais categorias": "MLB1953",
    "pet shop": "MLB1071",
    "saude": "MLB264586",
}

RE_ITEM_ID = re.compile(r"MLB-?\d+", re.IGNORECASE)
HOST_ML = "mercadolivre.com.br"


def _normalizar_texto(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9\s]", "", sem_acento.lower()).strip()


def resolver_categoria(categoria: str | None) -> str | None:
    """Aceita um id MLB ou um nome de categoria da referência antiga."""
    if not categoria:
        return None
    texto = categoria.strip()
    if re.fullmatch(r"MLB\d+", texto, re.IGNORECASE):
        return texto.upper()
    chave = _normalizar_texto(texto)
    if chave in CATEGORIAS_ML:
        return CATEGORIAS_ML[chave]
    if len(chave) < 3:  # "" ou "a" casariam com qualquer categoria
        return None
    return next((id_ml for nome, id_ml in CATEGORIAS_ML.items() if chave in nome), None)


def slug_busca(termo: str) -> str:
    """Slug da lista de busca: sem acento, minúsculo, só [a-z0-9] separados por "-".

    O ML responde sem produtos quando o acento vai percent-encoded no slug
    ("autom%C3%A1tico"); "automatico" funciona. ValueError se nada sobrar.
    """
    sem_acento = "".join(c for c in unicodedata.normalize("NFKD", termo) if not unicodedata.combining(c))
    slug = re.sub(r"[^a-z0-9]+", "-", sem_acento.lower()).strip("-")
    if not slug:
        raise ValueError("termo_invalido")
    return quote(slug, safe="")  # nada a codificar: só [a-z0-9-]


def url_busca(termo: str, pagina: int = 1) -> str:
    slug = slug_busca(termo)
    if pagina <= 1:
        return f"https://lista.mercadolivre.com.br/{slug}"
    inicio = (pagina - 1) * ITENS_POR_PAGINA + 1
    return f"https://lista.mercadolivre.com.br/{slug}_Desde_{inicio}_NoIndex_True"


def url_ofertas(tipo: str = "todas", categoria: str | None = None, pagina: int = 1, full: bool = False) -> str:
    """Página de ofertas; ``full`` filtra os enviados pelo Full (``shipping=fulfillment``)."""
    params = dict(TIPOS_OFERTA.get(tipo, {}))
    categoria_id = resolver_categoria(categoria)
    if categoria_id:
        params["category"] = categoria_id
    if full:
        params["shipping"] = "fulfillment"
    if pagina > 1:
        params["page"] = pagina
    return f"{URL_OFERTAS}?{urlencode(params)}" if params else URL_OFERTAS


def validar_url_produto(url: str) -> str:
    """URL de anúncio do ML, sem fragmento; nunca uma URL de afiliado."""
    texto = (url or "").strip()
    if not texto or any(c.isspace() for c in texto) or "\\" in texto or "@" in texto:
        raise ValueError("url_invalida")

    partes = urlsplit(texto)
    host = (partes.hostname or "").lower()
    if partes.scheme != "https" or not (host == HOST_ML or host.endswith("." + HOST_ML)):
        raise ValueError("url_invalida")
    if partes.username or partes.password:
        raise ValueError("url_invalida")
    try:
        if partes.port is not None:
            raise ValueError("url_invalida")
    except ValueError as exc:
        raise ValueError("url_invalida") from exc
    if not RE_ITEM_ID.search(texto):
        raise ValueError("url_invalida")
    return partes._replace(fragment="").geturl()


# Lista de produtos elegíveis a um cupom: link encurtado (bit.ly) do canal de
# afiliados que redireciona para uma lista comum do ML.
HOSTS_LISTA_ML = ("mercadolivre.com.br", "mercadolivre.com")
HOSTS_ENCURTADOR = ("bit.ly",)


def _host_em(host: str, permitidos: tuple[str, ...]) -> bool:
    return any(host == h or host.endswith("." + h) for h in permitidos)


def validar_url_lista(url: str) -> str:
    """URL https de bit.ly ou do ML, sem truques de host; devolve sem fragmento.

    Recusa espaço, barra invertida, "@", usuário/senha e porta: com eles o host
    lido aqui pode não ser o host que o navegador abre.
    """
    texto = (url or "").strip()
    if not texto or len(texto) > 2000 or any(c.isspace() for c in texto) or "\\" in texto or "@" in texto:
        raise ValueError("url_invalida")
    partes = urlsplit(texto)
    host = (partes.hostname or "").lower()
    if partes.scheme != "https" or partes.username or partes.password:
        raise ValueError("url_invalida")
    try:
        porta = partes.port
    except ValueError as exc:
        raise ValueError("url_invalida") from exc
    if porta is not None:
        raise ValueError("url_invalida")
    if not (host in HOSTS_ENCURTADOR or _host_em(host, HOSTS_LISTA_ML)):
        raise ValueError("url_invalida")
    return partes._replace(fragment="").geturl()


def e_url_ml(url: str) -> bool:
    """True se é https num host do ML (mercadolivre.com.br/.com e subdomínios)."""
    partes = urlsplit(url or "")
    return partes.scheme == "https" and _host_em((partes.hostname or "").lower(), HOSTS_LISTA_ML)
