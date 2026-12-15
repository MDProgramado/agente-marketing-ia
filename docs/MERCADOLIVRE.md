# Mercado Livre (entrada manual pelo bot e modo automático)

O Mercado Livre não tem API de afiliado: não há API para buscar produtos,
gerar link nem ler vendas. Há dois modos, que convivem:

- **manual (`/ml`)**, sempre disponível: você escolhe a oferta, gera o link no
  ML e manda para o bot do agente (seções 1 a 3);
- **automático (opcional)**: o `ml_service`, com um Chrome logado na sua
  conta, busca ofertas e gera o link na Barra de Afiliados (seção 4 e
  [ML_SERVICE.md](ML_SERVICE.md)).

No modo manual, você escolhe a oferta, gera o link no ML e manda para o bot
do agente. A partir daí ela segue o **mesmo fluxo** da
Shopee:
- histórico de preço próprio;
- cooldown de republicação e filtro de quase duplicados;
- fila do canal do nicho e aprovação (`REQUIRE_APPROVAL`);
- fila do WhatsApp.

> **Antes de começar:** o Programa de Afiliados do Mercado Livre exige que os
> canais onde você divulga estejam **declarados no seu cadastro de afiliado**.
> Cadastre cada canal do Telegram (e o Canal do WhatsApp, se usar) na Central
> de Afiliados antes de postar. Link usado em canal não declarado pode não
> render comissão ou levar ao descredenciamento.

## 1. Gere o link de afiliado

1. Entre no Mercado Livre com a conta de afiliado.
2. Abra a página do produto. Com a **Barra de Afiliados** ativa, use
   "Compartilhar" / "Gerar link" e copie o link curto (`https://meli.la/...`).
   A Central de Afiliados também gera links.
3. Anote o preço atual e, se houver, o cupom e a validade dele.

Regras do link (o bot recusa o que não seguir):
- **https**, de `meli.la`, `mercadolivre.com.br` ou `mercadolivre.com`;
- link longo do `mercadolivre.com.br` só com os parâmetros de afiliado
  (`matt_tool`/`matt_word`). O **link cru do anúncio** é recusado, porque não
  renderia comissão. Na dúvida, use o `meli.la`;
- sem parâmetros de rastreio de terceiros (`utm_*`, `af_*`...), nem na
  query nem depois do `#`;
- sem usuário/senha (`@`), porta, espaço ou barra invertida;
- até 300 caracteres (a legenda do Telegram tem limite de 1024).

## 2. Mande ao bot (só o ADMIN_CHAT_ID é aceito)

```
/ml <categoria ou grupo> | <título> | <preço> | <link de afiliado> | <cupom opcional>
```

Com uma categoria (ex.: `pet`), a oferta vai para os grupos dela; com um grupo
(ex.: `grupo_pet`), só para ele ([GRUPOS.md](GRUPOS.md)).

Exemplos:

```
/ml tecnologia | Fone Bluetooth X | 89,90 | https://meli.la/1AbCdEf | mlb MLB1234567890
/ml pet | Cama pet M | R$ 59,90 | https://meli.la/2XyZ | mlb MLB-998877665 | PET10 até 30/11 23:59
/ml casa | Luminária LED | 120 | https://meli.la/3Qw | https://produto.mercadolivre.com.br/MLB-556677889-luminaria-_JM | https://http2.mlstatic.com/foto.jpg
```

- **Código do anúncio (recomendado):** `mlb MLB1234567890` (com ou sem hífen)
  ou a **URL do anúncio** (a página do produto, com `MLB...`). Ele vira o id
  do produto no agente. Assim, links `meli.la` diferentes do mesmo produto
  compartilham o histórico de preço e o cooldown. O post continua usando o
  **link de afiliado**; a URL do anúncio só serve para o id. O código aparece
  na URL da página do produto (`MLB-1234567890`) e na Central de Afiliados.

- **Foto:** mande a foto do produto **com o comando na legenda** (anexar
  imagem → escrever o `/ml ...` no campo de legenda). Ou coloque uma URL
  `https` **de imagem** como campo extra: que termine em `.jpg`, `.png`,
  `.webp` etc. ou que seja do `mlstatic.com`. Sem imagem, o bot recusa. Uma
  URL `https` que não é imagem nem anúncio com `MLB` dá erro: o bot não
  adivinha o que ela é.
- **Preço:** `89,90`, `R$ 1.234,56` ou `89.90`.
- **Cupom:** `CODIGO até DD/MM HH:MM` (ou `DD/MM/AAAA`, ou ISO). **A validade
  é obrigatória**. Sem hora, vale até 23:59 (também na data ISO); sem ano, é a
  próxima ocorrência da data (em 29/12, `05/01` é janeiro do ano seguinte); o
  fuso é o `TIMEZONE`. Validade a mais de 400 dias é recusada. O cupom
  entra ativo, preso a esse produto, e sai do post quando vencer.
- **Preço riscado do ML** (opcional): `de 129,90`. Fica só como registro e
  **nunca** aparece como "de" no post. O "de" só aparece com o histórico
  próprio, quando a queda é real (mesma regra da Shopee).

O bot responde com o número do post agendado, ou com o motivo de não ter
agendado. Os motivos possíveis:
- nicho sem canal;
- produto já na fila, ou publicado há pouco (cooldown; post rejeitado ou
  expirado não conta);
- cupom vencido.

Título parecido com um post recente do nicho **não bloqueia** a entrada
manual (a escolha é sua): o bot só avisa "parece o mesmo produto do post #N".

## 3. O que muda em relação à Shopee

| | Shopee | Mercado Livre (manual, `/ml`) | Mercado Livre (automático) |
|---|---|---|---|
| Descoberta | automática (busca por nicho) | você escolhe | automática, em rodízio com a Shopee (`DISCOVERY_SOURCES`) |
| Link de afiliado | API oficial, com sub_ids por post | o link que você gerou | Barra de Afiliados pelo `ml_service` (`meli.la`, sem sub_ids), validado e em cache por item |
| Score mínimo | sim | não (a escolha é sua) | sim (peso da comissão redistribuído) |
| Histórico de preço / "de" | sim | sim, a partir das ofertas que você manda | sim, a partir das buscas; o "preço anterior" do ML nunca vira "de" |
| Watchlist noturna | sim | não (não há como consultar preço) | não |
| Relâmpago | não (a API não identifica) | não | não |
| Vendas e comissão no dashboard | sim (conversionReport) | não: confira na Central de Afiliados do ML | não: confira na Central de Afiliados do ML |

O histórico só cresce quando você manda a mesma oferta de novo em outros dias.
Para o "de" aparecer, vale a mesma regra da Shopee:
- pelo menos 5 registros cobrindo 7 dias (`PRICE_HISTORY_MIN_POINTS` /
  `PRICE_HISTORY_MIN_DAYS`);
- referência = mediana dos registros **sem os 3 dias mais recentes**, com
  pelo menos 3 registros nessa base (`PRICE_REF_MIN_BASIS_POINTS`);
- preço atual pelo menos 10% abaixo da referência (`REAL_PROMO_MIN_DROP_PCT`);
- e abaixo do p25 de todos os registros da janela
  (`REAL_PROMO_MAX_PERCENTILE`).

**Como o agente reconhece o mesmo produto:**

1. **Informe o código MLB.** É o caminho certo: `mlb MLB...` ou a URL do
   anúncio. Com ele, links diferentes do mesmo produto acumulam um histórico só.
2. Se o link de afiliado já contém `MLB...` (link longo do mercadolivre.com.br),
   ele é usado automaticamente.
3. **Plano B:** com link `meli.la` e sem MLB, o id é um hash do próprio link.
   Um link novo para o mesmo produto vira outro item, e o histórico e o
   cooldown recomeçam. O bot avisa nesse caso ("⚠️ Sem código MLB...").
   Se o título for parecido com um post recente do nicho, avisa também que
   "parece o mesmo produto do post #N". O aviso não bloqueia o agendamento.
   Repetir sempre o mesmo link funciona, mas depende de você lembrar.

**Decisão: o agente não abre o link `meli.la` para descobrir o MLB.** Ele
não faz nenhuma requisição para seguir o redirecionamento. Isso evita que uma
mensagem ao bot faça o servidor acessar URLs arbitrárias (risco de SSRF), e o
comportamento do redirecionamento do `meli.la` não foi verificado (pode
exigir cookies, mudar sem aviso ou cair em página de login). Por isso, o
código MLB vem de você.

## 4. Modo automático

Com o `ml_service` instalado na VPS ([ML_SERVICE.md](ML_SERVICE.md)) e
`DISCOVERY_SOURCES=shopee,mercadolivre`, o agente alterna a fonte a cada
ciclo. Nos ciclos do ML ele abre a página de ofertas de uma categoria do ML, só
Full (`shipping=fulfillment`, categorias em [GRUPOS.md](GRUPOS.md)), e, para
as que passam nos filtros, pede ao serviço o link `meli.la` gerado pela Barra
de Afiliados oficial, no Chrome logado na sua conta.

- O `/ml` continua valendo e não depende do serviço: o link que você manda é
  usado como está.
- O link devolvido pelo serviço passa pelo mesmo `validate_link` do `/ml`;
  link fora das regras da seção 1 é recusado (`link_refused`).
- O agente nunca acessa o Chrome nem o CDP: só o `ml_service`, por HTTP com
  token.
- Quando a sessão do Chrome expira, o alerta de saúde avisa no primeiro erro
  ("sessão do Chrome do ml_service expirou"): entre de novo pelo VNC
  ([ML_SERVICE.md](ML_SERVICE.md), seção 6).
- O "preço anterior" que o ML mostra fica registrado como `was` e não aparece
  como "de" na legenda; o "de" continua vindo só do histórico próprio.
