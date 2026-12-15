# AGENTS.md

## Projeto

Agente Python assíncrono que descobre produtos da Shopee, gera links de afiliado e publica em canais do Telegram organizados em 7 grupos de destino (mapeamento de categorias e grupos em `config/routing.py`, ver `docs/GRUPOS.md`). Também recebe ofertas do Mercado Livre por entrada manual (`/ml`) ou, opcionalmente, pelo serviço isolado `ml_service/` (Chrome logado via CDP), e leva as ofertas ao WhatsApp: fila assistida (lotes para o admin colar no Canal) ou, opcionalmente, mensagens nos grupos por nicho pelo container do WAHA (não oficial, ver `docs/WHATSAPP.md`). Opcionalmente, cria posts com os cupons do canal oficial de afiliados do ML, lidos pelo container isolado `coupon_reader/` (ver `docs/CUPONS.md`).

## Segurança

- Nunca committar `.env`, `.env.coupons`, `.env.waha`, `.venv`, `*.db` ou `videos/`.
- Nunca imprimir chaves, tokens ou segredos em logs.

## Links de afiliado

- Todo link de afiliado deve vir da API oficial.
  - Exceção: o Mercado Livre não tem API de afiliado. O link é o gerado pela Barra de Afiliados oficial (pelo admin no `/ml` ou pelo `ml_service` com o Chrome logado), sempre validado por `validate_link` (`services/marketplaces/manual.py`): `meli.la` ou link do ML com `matt_tool`/`matt_word`; link cru de anúncio é recusado. O agente nunca acessa o CDP, só o `ml_service`.
- Nunca publicar URL crua de produto.
- Nunca publicar URL com parâmetros de tracking de terceiros (ex.: `utm_source`, `af_*`).

## Cupons do Mercado Livre

- O preço com cupom é sempre estimativa, com "~"; só cupons do canal oficial (`COUPON_CHANNEL_ID`, lido pelo `coupon_reader`).
- O agente NUNCA guarda a sessão do Telegram (`TG_*` só em `.env.coupons`, carregado só pelo `coupon_reader`). O `coupon_reader` NUNCA acessa o banco nem o token do bot, nunca envia mensagem e nunca entra em chat.

## WhatsApp (WAHA)

- A sessão do WhatsApp fica SÓ no container do WAHA; o agente só tem `WAHA_URL` e `WAHA_API_KEY`. As credenciais do painel ficam em `.env.waha`, que o agente nunca carrega, e o WAHA nunca recebe variável do agente.
- O WAHA nunca publica porta para a internet (só `127.0.0.1:3000`), e a imagem fica fixada numa versão.
- Um post nunca é reenviado: envio incerto vira `unknown`. Com o kill switch ligado nada sai; ele só desliga com `/wa_on`.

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
