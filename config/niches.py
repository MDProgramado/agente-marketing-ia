"""Nichos e keywords de busca na Shopee.

A chave do nicho é usada como sub_id no link de afiliado e para escolher o
canal do Telegram, por isso deve ser ASCII alfanumérica minúscula.
"""

NICHES: dict[str, list[str]] = {
    "beleza": [
        "produtos skincare viral tiktok",
        "makeup viral shopee",
        "cuidados com a pele rotina simples",
        "perfumes importados baratos review",
    ],
    "moda": [
        "roupas casuais femininas tendência",
        "tênis conforto estilo shopee",
        "acessórios de moda viral",
        "jaquetas jeans masculinas review",
    ],
    "casa": [
        "decoração sala barata shopee",
        "organizadores de cozinha viral",
        "utensílios domésticos inteligentes",
        "iluminação criativa casa",
    ],
    "fitness": [
        "equipamentos academia caseira",
        "suplementos fitness review",
        "roupas fitness conforto",
        "balança inteligente promoção",
    ],
    "pet": [
        "brinquedos interativos para cães",
        "cama pet conforto",
        "acessórios gatos viral",
        "produtos banho pet review",
    ],
    "tecnologia": [
        "fones bluetooth baratos shopee",
        "smartwatch saúde esporte",
        "carregador portátil rápido",
        "caixa som portátil prova d'água",
    ],
    "cozinha": [
        "eletroportáteis cozinha review",
        "panelas antiaderentes baratas",
        "utensílios de bolo viral",
        "processador de alimentos compacto",
    ],
    "infantil": [
        "brinquedos educativos crianças",
        "jogos tabuleiro criativos",
        "bonecos ação coleção shopee",
        "videogame portátil retro",
    ],
    "ferramentas": [
        "ferramentas manuais multiúso",
        "organizador oficina barato",
        "kit jardinagem promoção",
        "furadeira bateria leve",
    ],
    "automotivo": [
        "acessórios carro organizador",
        "película protetora tela automotiva",
        "câmera ré sem fio",
        "purificador ar veicular",
    ],
}

# Compatibilidade: lista plana de todas as keywords.
NICHE_QUERIES: list[str] = [q for qs in NICHES.values() for q in qs]
