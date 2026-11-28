"""Nichos e keywords de busca na Shopee.

A chave do nicho é usada como sub_id no link de afiliado e para escolher o
canal do Telegram, por isso deve ser ASCII alfanumérica minúscula.

Keywords: use o NOME DO PRODUTO, curto, como um comprador digitaria na busca
da Shopee. Palavras como "viral", "tiktok", "review", "barato" ou "shopee"
atrapalham: trazem anúncios que abusam desses termos, com poucas vendas, e
que quase nunca passam no MIN_SCORE. A busca já ordena por mais vendidos
(SHOPEE_SORT_TYPE=2).
"""

NICHES: dict[str, list[str]] = {
    "beleza": [
        "sérum facial",
        "protetor solar facial",
        "base líquida",
        "máscara de cílios",
        "perfume feminino",
        "secador de cabelo",
        "chapinha",
        "kit pincel maquiagem",
    ],
    "moda": [
        "tênis feminino",
        "tênis masculino",
        "bolsa feminina",
        "óculos de sol",
        "relógio masculino",
        "camiseta oversized",
        "vestido feminino",
        "carteira masculina",
    ],
    "casa": [
        "organizador de cozinha",
        "luminária led",
        "jogo de cama",
        "cortina blackout",
        "tapete sala",
        "fita led",
    ],
    "fitness": [
        "faixa elástica",
        "halter",
        "tapete de yoga",
        "legging fitness",
        "balança digital",
        "corda de pular",
    ],
    "pet": [
        "brinquedo para cachorro",
        "cama pet",
        "arranhador para gato",
        "comedouro automático",
        "coleira peitoral",
        "fonte para gato",
    ],
    "tecnologia": [
        "fone bluetooth",
        "smartwatch",
        "carregador portátil",
        "caixa de som bluetooth",
        "mouse sem fio",
        "cabo usb tipo c",
    ],
    "cozinha": [
        "panela antiaderente",
        "jogo de facas",
        "potes herméticos",
        "mixer de mão",
        "garrafa térmica",
        "forma de silicone",
    ],
    "infantil": [
        "brinquedo educativo",
        "blocos de montar",
        "quebra cabeça infantil",
        "pelúcia",
        "massinha de modelar",
        "mochila infantil",
    ],
    "ferramentas": [
        "parafusadeira",
        "jogo de chaves",
        "trena digital",
        "kit ferramentas",
        "furadeira",
        "lanterna tática",
    ],
    "automotivo": [
        "suporte celular carro",
        "carregador veicular",
        "aspirador automotivo",
        "câmera de ré",
        "organizador porta malas",
        "capa de volante",
    ],
    "eletrodomesticos": [
        "air fryer",
        "aspirador de pó vertical",
        "liquidificador portátil",
        "cafeteira elétrica",
        "ventilador de mesa",
        "panela elétrica de arroz",
    ],
    "saude": [
        "massageador elétrico",
        "medidor de pressão digital",
        "termômetro digital",
        "oxímetro de dedo",
        "escova de dente elétrica",
        "umidificador de ar",
    ],
    "esporte": [
        "garrafa térmica academia",
        "corda de pular",
        "luva de academia",
        "faixa elástica exercício",
        "bola de futebol",
        "acessórios bicicleta",
    ],
    # Mesmas categorias de "pet", para quem nomeou o canal como "petshop".
    "petshop": [
        "brinquedo para cachorro",
        "cama pet",
        "arranhador para gato",
        "comedouro automático",
        "coleira peitoral",
        "tapete higiênico",
    ],
}

# Compatibilidade: lista plana de todas as keywords.
NICHE_QUERIES: list[str] = [q for qs in NICHES.values() for q in qs]
