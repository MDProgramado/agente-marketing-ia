# AGENTS.md

## Projeto

Agente Python assíncrono que descobre produtos da Shopee, gera links de afiliado e publica em canais do Telegram organizados por nicho. Alvo futuro: Mercado Livre e WhatsApp.

## Segurança

- Nunca committar `.env`, `.venv`, `*.db` ou `videos/`.
- Nunca imprimir chaves, tokens ou segredos em logs.

## Links de afiliado

- Todo link de afiliado deve vir da API oficial.
- Nunca publicar URL crua de produto.
- Nunca publicar URL com parâmetros de tracking de terceiros (ex.: `utm_source`, `af_*`).

## Dependências

- Toda dependência nova deve entrar no `requirements.txt` no mesmo commit.

## Verificação

- Cada tarefa termina executando:
  - `pytest`
  - `python -c "import main"`
- Mostre a saída de ambos os comandos.

## Commits

- Faça commits pequenos, um por tarefa.
- Use mensagens em português, no imperativo.
