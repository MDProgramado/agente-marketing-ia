"""Mapeamento central: o que buscar (categorias) e para onde vai (grupos).

**Grupos** são os destinos: cada um tem um canal no Telegram
(``TELEGRAM_CHANNELS``) e, opcionalmente, um grupo no WhatsApp
(``WHATSAPP_GROUPS``), chaveados pelo id do grupo. É o grupo que fica em
``ScheduledPost.niche`` e é por ele que valem dedup, cooldown e limites.

**Categorias** são a taxonomia de busca, a mesma para os dois marketplaces:
ids de categoria do Mercado Livre (``ml``, buscados em
``/ofertas?category=ID&shipping=fulfillment``) e keywords da Shopee
(``shopee``, no ``productOfferV2``). Cada categoria diz em ``groups`` para onde
suas ofertas vão; ``routes`` refinam pelo título (se várias casarem, vale a soma;
``groups=()`` descarta a oferta). ``SEARCH_RULES`` é a lista plana das buscas,
cada uma com o seu ``target_groups``.

**Buscas dos grupos** (``GROUP_SEARCHES``) são keywords próprias de cada grupo,
além das categorias que levam a ele; o ciclo do estoque alterna as duas.

Keywords da Shopee: use o NOME DO PRODUTO, curto, como um comprador digitaria.
Palavras como "viral", "tiktok", "review", "barato" ou "shopee" trazem
anúncios fracos que quase nunca passam no MIN_SCORE.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MULHER = "grupo_mulher"
TECNOLOGIA = "grupo_tecnologia"
PET = "grupo_pet"
HOMEM = "grupo_homem"
MATERNIDADE_AUTO = "grupo_maternidade_auto"
CASA = "grupo_casa"
ELETRODOMESTICOS = "grupo_eletrodomesticos"

GROUPS: dict[str, str] = {
    MULHER: "Promo Delas (beleza e cuidado pessoal), moda, saúde, academia e automotivo",
    TECNOLOGIA: "Hardware, periféricos gamer, eletrônicos e decoração de setup",
    PET: "Cães, gatos e pets em geral",
    HOMEM: "Esporte, ferramentas, saúde, academia, moda masculina e bônus masculino (barbeadores, perfumes)",
    MATERNIDADE_AUTO: "Maternidade, bebês e itens automotivos para bebês e família",
    CASA: "Casa e decoração, pet, ferramentas e automotivo",
    ELETRODOMESTICOS: "Eletrodomésticos: air fryer, aspiradores, cafeteiras, liquidificadores, ventiladores",
}

GROUP_PREFIX = "grupo_"

# Nome real do grupo no Telegram e no WhatsApp, usado em texto público (título dos lotes do WhatsApp).
GROUP_LABELS: dict[str, str] = {
    MULHER: "Promo Delas",
    TECNOLOGIA: "Achadinhos do Mundo Tec",
    PET: "Promo dos Pets",
    HOMEM: "Promo Deles",
    MATERNIDADE_AUTO: "Promo dos Babys",
    CASA: "Promo da Casa",
    ELETRODOMESTICOS: "Promo dos Eletrodomésticos",
}


def group_label(group: str) -> str:
    return GROUP_LABELS.get(group) or group.capitalize()


def group_tag(group: str) -> str:
    """Id curto e alfanumérico do grupo, para o sub_id do link (a Shopee só aceita [A-Za-z0-9])."""
    return group.removeprefix(GROUP_PREFIX).replace("_", "")


def resolve_group(key: str) -> str | None:
    """Id do grupo para uma chave do .env: o próprio id ou ele sem o prefixo ("pet" → "grupo_pet")."""
    key = key.strip().lower()
    if key in GROUPS:
        return key
    return GROUP_PREFIX + key if GROUP_PREFIX + key in GROUPS else None


@dataclass(frozen=True)
class Route:
    """Refino pelo título: se alguma palavra casar (e nenhuma de ``unless``), a oferta vai para ``groups``."""
    words: tuple[str, ...]
    groups: tuple[str, ...]
    unless: tuple[str, ...] = ()


@dataclass(frozen=True)
class Category:
    description: str
    groups: tuple[str, ...]
    ml: tuple[str, ...] = ()
    shopee: tuple[str, ...] = ()
    routes: tuple[Route, ...] = ()


# Palavras e frases casam inteiras no título (sem acento, minúsculas); com "*"
# no fim, casam o começo da palavra: "masculin*" casa "masculino" e "masculina".
MASCULINO = ("masculin*", "homem", "homens", "barbeador*", "barba", "aparador de pelos", "pos barba",
             "maquina de cortar", "cortador de cabelo")
FEMININO = ("feminin*", "mulher", "mulheres", "legging*", "sutia*", "gestante*")
BEBE = ("bebe", "bebes", "infantil", "infantis", "crianca*", "cadeirinha*", "assento de elevacao")
SETUP = ("gamer", "setup", "rgb")
# Não é produto masculino: "Homem-Aranha".
NAO_MASCULINO = ("homem aranha",)
# Cuidado pessoal masculino: fica no grupo_homem mesmo que o título cite mulher ou criança.
CUIDADO_MASCULINO = ("barbeador*", "barba", "aparador*", "maquina*", "perfume*")

_MASCULINO = Route(MASCULINO, (HOMEM,), unless=NAO_MASCULINO)
# Saúde e academia vão para os dois grupos, menos o que é só de um deles
# (se o título citar os dois, vai para os dois).
_POR_GENERO = (_MASCULINO, Route(FEMININO, (MULHER,)))

CATEGORIES: dict[str, Category] = {
    "beleza": Category(
        "Beleza e cuidado pessoal (Promo Delas)", (MULHER,), ml=("MLB1246",),
        shopee=("sérum facial", "protetor solar facial", "base líquida", "máscara de cílios", "perfume feminino",
                "secador de cabelo", "chapinha", "kit pincel maquiagem", "shampoo", "máscara capilar", "óleo capilar",
                "escova secadora", "babyliss", "kit cronograma capilar", "condicionador"),
        # MLB1246 traz também barbeador e perfume masculino: esses vão para o grupo_homem.
        routes=(_MASCULINO,),
    ),
    "masculino": Category(
        "Bônus masculino: barbeadores, cortadores, perfumes, relógios, tênis e carteiras", (HOMEM,),
        shopee=("barbeador elétrico", "máquina de cortar cabelo", "aparador de pelos", "perfume masculino",
                "kit barba", "relógio masculino", "tênis masculino", "carteira masculina"),
        # As buscas de moda trazem também unissex, feminino e infantil: mesmos destinos da "moda".
        routes=(
            Route((*FEMININO, "unissex"), (MULHER,), unless=CUIDADO_MASCULINO),
            Route(BEBE, (MATERNIDADE_AUTO,), unless=CUIDADO_MASCULINO),
        ),
    ),
    "moda": Category(
        "Calçados, roupas e bolsas", (MULHER,), ml=("MLB1430",),
        shopee=("tênis feminino", "bolsa feminina", "óculos de sol", "vestido feminino", "sandália feminina",
                "relógio feminino"),
        # Moda masculina vai só para o grupo_homem; unissex fica no grupo_mulher e roupa e
        # calçado de bebê, no grupo_maternidade_auto (mesmo que o título diga "masculino").
        routes=(
            Route(MASCULINO, (HOMEM,), unless=(*NAO_MASCULINO, *FEMININO, *BEBE, "unissex")),
            Route(FEMININO, (MULHER,)),
            Route(BEBE, (MATERNIDADE_AUTO,)),
        ),
    ),
    "saude": Category(
        "Saúde: suplementos, vitaminas, massageadores e cuidados pessoais", (MULHER, HOMEM), ml=("MLB264586",),
        shopee=("massageador elétrico", "medidor de pressão digital", "termômetro digital", "oxímetro de dedo",
                "escova de dente elétrica", "multivitamínico", "colágeno"),
        routes=_POR_GENERO,
    ),
    "fitness": Category(
        "Esporte e academia: suplementos, halteres, elásticos e garrafas", (MULHER, HOMEM), ml=("MLB1276",),
        shopee=("whey protein", "creatina", "halter", "faixa elástica", "tapete de yoga",
                "garrafa térmica academia", "corda de pular", "caneleira de peso"),
        routes=_POR_GENERO,
    ),
    "esporte": Category(
        "Esporte (futebol, bicicleta, corrida)", (HOMEM,),
        shopee=("bola de futebol", "chuteira", "luva de goleiro", "acessórios bicicleta", "luva de academia"),
    ),
    "ferramentas": Category(
        "Ferramentas", (HOMEM, CASA), ml=("MLB263532",),
        shopee=("parafusadeira", "furadeira", "jogo de chaves", "lavadora de alta pressão", "nível a laser",
                "trena digital", "kit ferramentas"),
    ),
    "automotivo": Category(
        "Acessórios para veículos", (MULHER, CASA), ml=("MLB5672",),
        shopee=("aspirador automotivo", "calibrador de pneu digital", "suporte celular carro",
                "kit limpeza automotiva", "organizador banco carro", "carregador veicular", "cera automotiva",
                "capa de banco carro", "tapete automotivo", "câmera de ré", "som automotivo bluetooth",
                "shampoo automotivo"),
        routes=(Route(BEBE, (MATERNIDADE_AUTO,)),),
    ),
    "automotivo_bebe": Category(
        "Passeio do bebê e itens automotivos para bebês e família", (MATERNIDADE_AUTO,),
        # MLB420409 Bebês > Passeio do Bebê (cadeirinhas, bebê conforto); MLB271308 Espelhos para Carros.
        ml=("MLB420409", "MLB271308"),
        shopee=("cadeirinha para carro", "bebê conforto", "espelho retrovisor bebê", "protetor de banco carro",
                "organizador banco traseiro infantil"),
    ),
    "maternidade": Category(
        "Maternidade e bebês", (MATERNIDADE_AUTO,), ml=("MLB1384",),
        shopee=("bolsa maternidade", "babá eletrônica", "bomba tira leite", "mamadeira", "kit higiene bebê",
                "trocador portátil"),
    ),
    "pet": Category(
        "Cães, gatos e pets em geral (Promo Pet)", (PET, CASA), ml=("MLB1071",),
        shopee=("ração", "tapete higiênico", "antipulgas", "fonte para gato", "arranhador para gato",
                "brinquedo para cachorro", "cama pet", "comedouro automático", "coleira peitoral",
                # Sem estas, o "shampoo" da beleza levaria shampoo de pet ao grupo_mulher.
                "shampoo para cachorro", "shampoo para gato", "shampoo para cães", "shampoo para gatos",
                "shampoo pet"),
    ),
    "casa": Category(
        "Casa, móveis e decoração", (CASA,), ml=("MLB1574",),
        shopee=("organizador de cozinha", "panela antiaderente", "potes herméticos", "jogo de cama",
                "cortina blackout", "luminária led", "tapete sala", "jogo de facas"),
        # Decoração de setup (fita LED RGB, luminária gamer) é do grupo_tecnologia.
        routes=(Route(SETUP, (TECNOLOGIA,)),),
    ),
    "eletrodomesticos": Category(
        "Eletrodomésticos", (ELETRODOMESTICOS,), ml=("MLB5726",),
        shopee=("air fryer", "aspirador de pó vertical", "robô aspirador", "cafeteira elétrica", "liquidificador",
                "ventilador"),
    ),
    "informatica": Category(
        "Hardware e periféricos", (TECNOLOGIA,), ml=("MLB1648",),
        shopee=("ssd nvme", "memória ram ddr4", "processador ryzen", "fonte atx", "cooler processador",
                "gabinete gamer", "teclado mecânico gamer", "mouse gamer", "mousepad gamer"),
    ),
    "eletronicos": Category(
        "Eletrônicos, áudio e vídeo", (TECNOLOGIA,), ml=("MLB1000", "MLB196208"),  # MLB196208: Áudio > Fones de Ouvido
        shopee=("headset gamer", "fone bluetooth", "caixa de som bluetooth", "smartwatch", "carregador portátil",
                # Acessórios de celular são do grupo_tecnologia (o suporte de carro é do automotivo).
                "capinha celular", "película celular", "cabo usb c", "cordão para celular", "suporte celular mesa"),
    ),
    "setup": Category(
        "Decoração de setup", (TECNOLOGIA,),
        shopee=("fita led rgb", "luminária gamer", "suporte monitor", "painel led hexagonal"),
    ),
}

# Nichos de antes da divisão em grupos (histórico de preço e cache de nicho
# gravados com eles continuam valendo).
LEGACY_CATEGORIES: dict[str, str] = {
    "tecnologia": "eletronicos",
    "cozinha": "casa",
    "petshop": "pet",
    "infantil": "maternidade",
}


# Chaves de TELEGRAM_CHANNELS/WHATSAPP_GROUPS de antes dos grupos que não
# viram grupo sozinhas ("pet", "casa" e "eletrodomesticos" viram): ignoradas com
# aviso, para o .env antigo não derrubar o dashboard e o MCP. O agente pede a troca.
LEGACY_NICHES = frozenset({
    "beleza", "moda", "fitness", "cozinha", "infantil", "ferramentas", "automotivo", "saude", "esporte", "petshop",
})


@dataclass(frozen=True)
class SearchRule:
    """Uma busca: ``query`` é keyword (Shopee) ou id de categoria (Mercado Livre).

    ``group`` só nas buscas próprias de um grupo (``GROUP_SEARCHES``); nelas,
    ``category`` é a categoria-base das ofertas achadas (ver ``group_search_category``).
    """
    source: str
    query: str
    category: str
    target_groups: tuple[str, ...]
    group: str = ""


SEARCH_RULES: tuple[SearchRule, ...] = tuple(
    SearchRule(source, query, key, category.groups)
    for key, category in CATEGORIES.items()
    for source, queries in (("mercadolivre", category.ml), ("shopee", category.shopee))
    for query in queries
)

# Buscas próprias de cada grupo, além das categorias que levam a ele: o ciclo do
# estoque (core/stock.py) alterna estas com as das categorias. "ml" leva ids de
# categoria do Mercado Livre (as das categorias já entram pelo CATEGORIES).
GROUP_SEARCHES: dict[str, dict[str, tuple[str, ...]]] = {
    MULHER: {
        "shopee": ("secador de cabelo", "chapinha", "escova secadora", "máscara capilar", "perfume feminino",
                   "bolsa feminina", "legging", "tênis feminino", "kit maquiagem", "sérum facial"),
        "ml": (),
    },
    HOMEM: {
        "shopee": ("perfume masculino", "barbeador elétrico", "máquina de cortar cabelo", "relógio masculino",
                   "tênis masculino", "chuteira", "whey protein", "creatina", "parafusadeira", "jogo de chaves"),
        "ml": (),
    },
    CASA: {
        "shopee": ("organizador de cozinha", "jogo de cama", "panela antiaderente", "potes herméticos",
                   "cortina blackout", "luminária led", "tapete sala", "toalha de banho"),
        "ml": (),
    },
    ELETRODOMESTICOS: {
        "shopee": ("air fryer", "robô aspirador", "aspirador vertical", "cafeteira", "liquidificador", "ventilador",
                   "sanduicheira", "purificador de água"),
        "ml": (),
    },
    TECNOLOGIA: {
        "shopee": ("fone bluetooth", "smartwatch", "ssd", "mouse gamer", "teclado mecânico", "carregador portátil",
                   "caixa de som bluetooth", "headset gamer"),
        "ml": (),
    },
    PET: {
        "shopee": ("ração", "tapete higiênico", "antipulgas", "arranhador", "cama pet", "fonte para gato",
                   "brinquedo para cachorro", "coleira peitoral"),
        "ml": (),
    },
    MATERNIDADE_AUTO: {
        "shopee": ("fralda", "lenço umedecido", "mamadeira", "babá eletrônica", "bolsa maternidade",
                   "cadeirinha para carro", "bebê conforto", "kit higiene bebê"),
        "ml": (),
    },
}

# Categoria-base de uma busca do grupo que não está em nenhuma categoria dele
# ("fralda", "toalha de banho", "sanduicheira").
GROUP_MAIN_CATEGORY: dict[str, str] = {
    MULHER: "beleza",
    HOMEM: "masculino",
    CASA: "casa",
    ELETRODOMESTICOS: "eletrodomesticos",
    TECNOLOGIA: "eletronicos",
    PET: "pet",
    MATERNIDADE_AUTO: "maternidade",
}


def resolve_category(key: str | None) -> str | None:
    if not key:
        return None
    key = key.strip().lower()
    key = LEGACY_CATEGORIES.get(key, key)
    return key if key in CATEGORIES else None


def _normalize(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return " " + re.sub(r"[^a-z0-9]+", " ", plain.lower()).strip() + " "


def _matches(words: tuple[str, ...], title: str) -> bool:
    """``title`` já normalizado (com espaço nas pontas)."""
    for word in words:
        if word.endswith("*"):
            if " " + _normalize(word[:-1]).strip() in title:
                return True
        elif _normalize(word) in title:
            return True
    return False


def _in_order(groups) -> tuple[str, ...]:
    order = list(GROUPS)
    return tuple(sorted(set(groups), key=order.index))


def possible_groups(category: str) -> set[str]:
    """Todos os grupos aonde uma oferta da categoria pode ir (padrão e refinos pelo título)."""
    cat = CATEGORIES[category]
    return {*cat.groups, *(g for route in cat.routes for g in route.groups)}


def active_categories(channels) -> set[str]:
    """Categorias com pelo menos um grupo de destino em ``channels`` (os grupos com canal)."""
    have = set(channels)
    return {k for k in CATEGORIES if possible_groups(k) & have}


def groups_for(category: str | None, title: str) -> tuple[str, ...]:
    """Grupos de destino de uma oferta da categoria, refinados pelo título."""
    key = resolve_category(category)
    if key is None:
        return ()
    cat = CATEGORIES[key]
    normalized = _normalize(title)
    hits = [r for r in cat.routes if _matches(r.words, normalized) and not _matches(r.unless, normalized)]
    if not hits:
        return cat.groups
    if len(hits) == 1:
        return hits[0].groups
    # Mais de um refino (ex.: "masculino e feminino"): a soma deles.
    return _in_order(g for r in hits for g in r.groups)


# Palavras que não dizem nada sobre a categoria.
_STOPWORDS = frozenset({
    "para", "com", "sem", "kit", "jogo", "tipo", "novo", "nova", "original", "premium", "cabo", "mesa", "capa",
})


def _common_words(category: Category, normalized: str) -> int:
    """Quantas palavras do título (já normalizado) estão nas keywords da Shopee da categoria."""
    keywords = {w for kw in category.shopee for w in _normalize(kw).split() if len(w) > 3}
    return len(set(normalized.split()) & keywords - _STOPWORDS)


def category_for_title(title: str, channels=None) -> str | None:
    """Categoria cujas keywords da Shopee mais aparecem no título (ou None).

    Para ofertas que chegam sem categoria (relâmpago, watchlist, cupom do ML).
    A categoria só vale com uma keyword INTEIRA no título ou pelo menos 2 palavras
    em comum com as keywords dela (uma palavra só, como "celular", não decide).
    Conta palavras com mais de 3 letras (fora as genéricas), e cada keyword
    inteira soma 2 pontos. Com ``channels`` (grupos com canal), só entram
    categorias que, para ESTE título, levam a um desses grupos. Empate = None:
    na dúvida não adivinha (o cupom pergunta ao LLM).
    """
    normalized = _normalize(title)
    have = set(channels) if channels is not None else None
    scores: dict[str, int] = {}
    for key, cat in CATEGORIES.items():
        if have is not None and not set(groups_for(key, title)) & have:
            continue
        phrases = sum(2 for kw in cat.shopee if _normalize(kw) in normalized)
        common = _common_words(cat, normalized)
        if phrases or common >= 2:
            scores[key] = common + phrases
    if not scores:
        return None
    best = max(scores.values())
    winners = [k for k, s in scores.items() if s == best]
    return winners[0] if len(winners) == 1 else None


PET_WORDS = ("pet", "pets", "cachorro*", "cao", "caes", "gato*", "dog", "cat", "filhote*")
# Títulos destes públicos ficam no grupo deles (ver ``reclassify``).
_PUBLICO = ((BEBE, MATERNIDADE_AUTO), (FEMININO, MULHER), (PET_WORDS, PET))
# Keywords que no título costumam ser só um acessório do produto ("Luminária com
# Cabo USB C") ou que valem para vários públicos ("Shampoo para Cães", "Shampoo
# Automotivo", "Condicionador de Tecidos"): sozinhas, não trocam a categoria.
# A busca por elas continua.
_ACESSORIOS = frozenset({"cabo usb c", "shampoo", "condicionador"})


def reclassify(category: str, title: str, channels=None) -> str:
    """Categoria final de uma oferta achada pela busca de ``category``, conferida pelo título.

    A busca traz produtos de outras categorias ("suporte monitor" traz suporte de
    babá eletrônica). Só troca quando o título tem uma keyword INTEIRA da outra
    categoria e nenhuma da categoria da busca; na dúvida, mantém a da busca.

    Também mantém a da busca quando:
    - o título é de bebê, feminino ou pet e a busca já leva ao grupo desse público
      ("Termômetro Digital Infantil" em maternidade);
    - o título tem 2 palavras em comum com a busca e a outra categoria só tem
      keyword de uma palavra ("Cooler Ventilador para Processador" em informatica);
    - a única keyword da outra categoria é um acessório (``_ACESSORIOS``).
    """
    current = resolve_category(category)
    title_cat = category_for_title(title, channels)
    if current is None or title_cat is None or title_cat == current:
        return category
    normalized = _normalize(title)
    found = [kw for kw in CATEGORIES[title_cat].shopee if kw not in _ACESSORIOS and _matches((kw,), normalized)]
    if not found or _matches(CATEGORIES[current].shopee, normalized):
        return category
    groups = groups_for(current, title)
    if any(group in groups and _matches(words, normalized) for words, group in _PUBLICO):
        return category
    if _common_words(CATEGORIES[current], normalized) >= 2 and all(len(_normalize(kw).split()) == 1 for kw in found):
        return category
    return title_cat


# --- buscas próprias dos grupos ---

def _base_category(group: str, source: str, query: str) -> str:
    """Categoria-base de uma busca do grupo: entre as categorias cujos grupos padrão incluem o grupo,
    a que tem a mesma busca, depois a que tem uma busca que a contém ("ssd" → "ssd nvme"), depois a
    que tem um refino pelo título que leva ao grupo ("legging" → moda); senão, ``GROUP_MAIN_CATEGORY``."""
    keys = [key for key, cat in CATEGORIES.items() if group in cat.groups]
    if source == "mercadolivre":
        return next((key for key in keys if query in CATEGORIES[key].ml), GROUP_MAIN_CATEGORY[group])
    norm = _normalize(query)
    checks = (
        lambda cat: any(_normalize(kw) == norm for kw in cat.shopee),
        lambda cat: any(norm in _normalize(kw) for kw in cat.shopee),
        lambda cat: any(group in route.groups and _matches(route.words, norm) for route in cat.routes),
    )
    for check in checks:
        found = next((key for key in keys if check(CATEGORIES[key])), None)
        if found is not None:
            return found
    return GROUP_MAIN_CATEGORY[group]


GROUP_SEARCH_RULES: dict[str, tuple[SearchRule, ...]] = {
    group: tuple(
        SearchRule(source, query, base, CATEGORIES[base].groups, group=group)
        for source, queries in (("mercadolivre", searches.get("ml", ())), ("shopee", searches.get("shopee", ())))
        for query in queries
        for base in (_base_category(group, source, query),)
    )
    for group, searches in GROUP_SEARCHES.items()
}

# Títulos claramente de pet ou de bebê (ver ``group_search_category``). Mais estreitas
# que PET_WORDS e BEBE. "Gato", "gatinho" e "cachorro" sozinhos não decidem (estampa,
# "Orelha de Gato", "Cachorro Quente"); "para gato", "para cachorro" e "cães" decidem.
# "pet" (garrafa PET), "dog" (hot dog), "cat" (Caterpillar) e "infantil" também não.
_PET_CLARO = ("cao", "caes", "filhote*", "felino*", "canino*", "pets", "pet shop",
              "para cachorro*", "para cachorrinho*", "para gato*", "para gatinho*",
              "cachorro e gato", "cachorros e gatos", "gato e cachorro", "gatos e cachorros")
_NAO_PET = ("cachorro quente", "cachorros quentes", "orelha de gato", "orelhas de gato", "orelhinha de gato")
_BEBE_CLARO = ("bebe", "bebes", "recem nascido*")
# (palavras, exceções, grupo do público, categoria para onde a oferta vai)
_PUBLICO_CLARO = ((_PET_CLARO, _NAO_PET, PET, "pet"), (_BEBE_CLARO, (), MATERNIDADE_AUTO, "maternidade"))


def group_search_category(group: str, category: str, title: str, channels=None) -> str:
    """Categoria final de uma oferta achada pela busca própria do ``group`` (``GROUP_SEARCHES``).

    Passa pelo ``reclassify``, como as ofertas das buscas das categorias. Além
    disso, as buscas dos grupos são mais genéricas ("fralda", "cama pet") e trazem
    produtos de outro público: um título claramente de pet ou de bebê vai para a
    categoria desse público ("Fralda para Cães" da busca "fralda" vai para o pet).
    Fica a categoria da busca quando ela já leva ao grupo do público, quando o
    título também é do público do grupo da busca ou quando é dos dois públicos.
    Se o grupo do público não tiver canal, o roteamento normal decide (o pet
    também vai ao grupo_casa; sem nenhum canal, a oferta fica de fora).
    """
    category = reclassify(category, title, channels)
    normalized = _normalize(title)
    groups = groups_for(category, title)

    def clear(words, unless) -> bool:
        return _matches(words, normalized) and not _matches(unless, normalized)

    if any(clear(words, unless) for words, unless, public, _ in _PUBLICO_CLARO if public == group or public in groups):
        return category
    targets = [target for words, unless, public, target in _PUBLICO_CLARO
               if public not in groups and clear(words, unless)]
    return targets[0] if len(targets) == 1 else category
