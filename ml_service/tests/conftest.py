import copy
import json
import re
import sys
import types
from html.parser import HTMLParser

import pytest


class _Tag:
    def __init__(self, nome, atributos=None, pai=None):
        self.nome = nome
        self.atributos = dict(atributos or {})
        self.classes = set((self.atributos.get("class") or "").split())
        self.filhos = []
        self.textos = []
        self.pai = pai

    def ascendentes(self):
        atual = self.pai
        while atual is not None:
            yield atual
            atual = atual.pai

    def filhos_recursivos(self):
        for filho in self.filhos:
            yield filho
            yield from filho.filhos_recursivos()

    def get_text(self, strip=False):
        texto = " ".join(self.textos + [f.get_text() for f in self.filhos])
        return texto.strip() if strip else texto

    def get(self, nome, padrao=None):
        return self.atributos.get(nome, padrao)

    def __getitem__(self, nome):
        return self.atributos[nome]

    def select_one(self, seletor):
        for alternativa in seletor.split(","):
            partes = alternativa.split()
            for candidato in self.filhos_recursivos():
                if not _casa(candidato, partes[-1]):
                    continue
                ascendentes = list(candidato.ascendentes())
                if all(any(_casa(a, parte) for a in ascendentes) for parte in partes[:-1]):
                    return candidato
        return None


def _casa(tag, simples):
    cabecalho = simples.split("[", 1)[0]
    nome = re.match(r"^[a-zA-Z][\w-]*", cabecalho)
    if nome and tag.nome != nome.group(0).lower():
        return False
    if any(classe not in tag.classes for classe in re.findall(r"\.([\w-]+)", cabecalho)):
        return False
    for atributo, trecho in re.findall(r"\[([\w-]+)\*=['\"]?([^'\]]+)", simples):
        if trecho not in tag.get(atributo, ""):
            return False
    return True


class _Leitor(HTMLParser):
    VAZIOS = frozenset({"area", "base", "br", "embed", "hr", "img", "input", "link", "meta", "source"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.raiz = _Tag("root")
        self.pilha = [self.raiz]

    def handle_starttag(self, tag, attrs):
        atual = self.pilha[-1]
        novo = _Tag(tag.lower(), attrs, atual)
        atual.filhos.append(novo)
        if tag.lower() not in self.VAZIOS:
            self.pilha.append(novo)

    def handle_startendtag(self, tag, attrs):
        atual = self.pilha[-1]
        atual.filhos.append(_Tag(tag.lower(), attrs, atual))

    def handle_endtag(self, tag):
        for i in range(len(self.pilha) - 1, 0, -1):
            if self.pilha[i].nome == tag.lower():
                del self.pilha[i:]
                return

    def handle_data(self, data):
        self.pilha[-1].textos.append(data)


class _BeautifulSoup:
    def __init__(self, html, _parser):
        leitor = _Leitor()
        leitor.feed(html)
        self.raiz = leitor.raiz

    def select(self, seletor):
        return [tag for tag in self.raiz.filhos_recursivos() if _casa(tag, seletor)]

    def select_one(self, seletor):
        return self.raiz.select_one(seletor)


_modulo_bs4 = types.ModuleType("bs4")
_modulo_bs4.BeautifulSoup = _BeautifulSoup
sys.modules.setdefault("bs4", _modulo_bs4)


@pytest.fixture
def card_base():
    return {
        "polycard": {
            "metadata": {
                "id": "MLB1234567890",
                "url": "www.mercadolivre.com.br/produto-teste/p/MLB99999999",
                "url_params": "?pdp_filters=item_id%3AMLB1234567890",
                "url_fragments": "#polycard_client=search",
                "is_pad": "false",
                "signal": {"reviews_rating": 4.8, "sales": 500},
            },
            "pictures": {"pictures": [{"id": "123456-MLA123456789_112026"}]},
            "components": [
                {"type": "title", "title": {"text": "Fone Bluetooth Teste"}},
                {
                    "type": "price",
                    "price": {
                        "current_price": {"value": 89.9},
                        "price_labels": [
                            {"values": [{"key": "previous_price", "price": {"value": 119.9}}]}
                        ],
                        "discount_pct": 25,
                    },
                },
            ],
        }
    }


def _card_com(base, **mutacoes):
    card = copy.deepcopy(base)
    for caminho, valor in mutacoes.items():
        alvo = card
        partes = caminho.split(".")
        for parte in partes[:-1]:
            alvo = alvo[int(parte)] if parte.isdigit() else alvo[parte]
        alvo[partes[-1]] = valor
    return card


def _pagina_json(*cards, tokens=None):
    texto = json.dumps(list(cards), ensure_ascii=False, separators=(",", ":"))
    for original, substituto in (tokens or {}).items():
        texto = texto.replace(original, substituto)
    escapado = json.dumps(texto, ensure_ascii=False)[1:-1]
    return '<script>_n.ctx.s["nr"].q("' + escapado + '")</script>'


def _pagina_html():
    return """
    <div class="poly-card">
      <a class="poly-component__title"
         href="https://www.mercadolivre.com.br/fone-teste/p/MLB-9876543210#polycard_client=search">
        Fone HTML Teste
      </a>
      <div class="poly-price__current">
        <span class="andes-money-amount" aria-label="89 reais com 90 centavos"></span>
      </div>
      <s class="andes-money-amount" aria-label="119 reais com 90 centavos"></s>
      <span class="andes-money-amount__discount">25% OFF</span>
      <img src="https://http2.mlstatic.com/D_NQ_NP_654321-MLA987654321_112026-F.jpg" />
    </div>
    """


@pytest.fixture
def com_card():
    return _card_com


@pytest.fixture
def montar_json():
    return _pagina_json


@pytest.fixture
def montar_html():
    return _pagina_html
