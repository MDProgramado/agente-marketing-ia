# Mercado Livre (entrada manual pelo bot)

O Mercado Livre não tem API de afiliado: não dá para buscar produtos, gerar
link nem ler vendas automaticamente. Você escolhe a oferta, gera o link no
ML e manda para o bot do agente. A partir daí ela segue o **mesmo fluxo** da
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
   "Compartilhar" / "Gerar link" e copie o link (`https://meli.la/...` ou um
   link `mercadolivre.com.br/...`). A Central de Afiliados também gera links.
3. Anote o preço atual e, se houver, o cupom e a validade dele.

O link precisa ser **https**, de `mercadolivre.com.br`, `mercadolivre.com` ou
`meli.la`, e não pode ter parâmetros de rastreio de terceiros (`utm_*`,
`af_*`...). O bot recusa o que não seguir isso.

## 2. Mande ao bot (só o ADMIN_CHAT_ID é aceito)

```
/ml <nicho> | <título> | <preço> | <link de afiliado> | <cupom opcional>
```

Exemplos:

```
/ml tecnologia | Fone Bluetooth X | 89,90 | https://meli.la/1AbCdEf
/ml pet | Cama pet M | R$ 59,90 | https://meli.la/2XyZ | PET10 até 30/11 23:59
/ml casa | Luminária LED | 120 | https://meli.la/3Qw | https://http2.mlstatic.com/foto.jpg
```

- **Foto:** mande a foto do produto **com o comando na legenda** (anexar
  imagem → escrever o `/ml ...` no campo de legenda). Ou coloque uma URL
  `https` da imagem como campo extra. Sem imagem, o bot recusa.
- **Preço:** `89,90`, `R$ 1.234,56` ou `89.90`.
- **Cupom:** `CODIGO até DD/MM HH:MM` (ou `DD/MM/AAAA`, ou ISO). **A validade
  é obrigatória**. Sem hora, vale até 23:59; o fuso é o `TIMEZONE`. O cupom
  entra ativo, preso a esse produto, e sai do post quando vencer.
- **Preço riscado do ML** (opcional): `de 129,90`. Fica só como registro e
  **nunca** aparece como "de" no post. O "de" só aparece com o histórico
  próprio, quando a queda é real (mesma regra da Shopee).

O bot responde com o número do post agendado, ou com o motivo de não ter
agendado. Os motivos possíveis:
- nicho sem canal;
- produto enviado há pouco (cooldown);
- título quase igual a um post recente do nicho;
- cupom vencido.

## 3. O que muda em relação à Shopee

| | Shopee | Mercado Livre (manual) |
|---|---|---|
| Descoberta | automática (busca por nicho) | você escolhe |
| Link de afiliado | API oficial, com sub_ids por post | o link que você gerou |
| Score mínimo | sim | não (a escolha é sua) |
| Histórico de preço / "de" | sim | sim, a partir das ofertas que você manda |
| Watchlist noturna | sim | não (não há como consultar preço) |
| Vendas e comissão no dashboard | sim (conversionReport) | não: confira na Central de Afiliados do ML |

O histórico só cresce quando você manda a mesma oferta de novo em outros dias.
Para o "de" aparecer, são precisos pelo menos 5 registros cobrindo 7 dias
(`PRICE_HISTORY_MIN_POINTS` / `PRICE_HISTORY_MIN_DAYS`). O mesmo produto é
reconhecido pelo código `MLB...` do link. Com link `meli.la`, ele é
reconhecido pelo próprio link, então use sempre o mesmo link para o mesmo
produto.
