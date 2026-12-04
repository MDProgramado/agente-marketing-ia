# AGENTS.md

## Projeto

Agente Python assíncrono que descobre produtos da Shopee, gera links de afiliado e publica em canais do Telegram organizados por nicho. Também recebe ofertas do Mercado Livre por entrada manual (`/ml`) ou, opcionalmente, pelo serviço isolado `ml_service/` (Chrome logado via CDP), e monta lotes para o Canal do WhatsApp (fila assistida e, opcionalmente, envio não oficial em `whatsapp_sender/`). Opcionalmente, cria posts com os cupons do canal oficial de afiliados do ML, lidos pelo container isolado `coupon_reader/` (ver `docs/CUPONS.md`).

## Segurança

- Nunca committar `.env`, `.venv`, `*.db` ou `videos/`.
- Nunca imprimir chaves, tokens ou segredos em logs.

## Links de afiliado

- Todo link de afiliado deve vir da API oficial.
  - Exceção: o Mercado Livre não tem API de afiliado. O link é o gerado pela Barra de Afiliados oficial (pelo admin no `/ml` ou pelo `ml_service` com o Chrome logado), sempre validado por `validate_link` (`services/marketplaces/manual.py`): `meli.la` ou link do ML com `matt_tool`/`matt_word`; link cru de anúncio é recusado. O agente nunca acessa o CDP, só o `ml_service`.
- Nunca publicar URL crua de produto.
- Nunca publicar URL com parâmetros de tracking de terceiros (ex.: `utm_source`, `af_*`).

## Cupons do Mercado Livre

- O preço com cupom é sempre estimativa, com "~"; só cupons do canal oficial (`COUPON_CHANNEL_ID`, lido pelo `coupon_reader`).
- O agente NUNCA guarda a sessão do Telegram (`TG_*` só em `.env.coupons`, carregado só pelo `coupon_reader`). O `coupon_reader` NUNCA acessa o banco nem o token do bot, nunca envia mensagem e nunca entra em chat.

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
