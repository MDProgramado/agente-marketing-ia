# Quase duplicados (services/dedup.py)

O mesmo produto aparece em várias lojas com títulos um pouco diferentes. Para
não postar a mesma oferta duas vezes, o agente pula um produto cujo título é
parecido demais com outro do mesmo ciclo ou de um post recente do nicho (últimos
`NEAR_DUPLICATE_DAYS`, padrão 7). O próprio item nunca conta: republicar o
mesmo produto é decidido pelo cooldown.

## Regra

1. **Normalização:** minúsculas, sem acento, sem palavras vazias ("de",
   "com", "para"...). Medidas viram um token só: "128 GB" e "128gb" →
   `128gb`; "10,1 kg" e "10.1kg" → `10.1kg`; "1,5 L" e "1.5 litros" → `1.5l`.
2. **Tokens de modelo/medida:** palavras com dígito (`s24`, `128gb`, `15kg`,
   `d20`, `y68`, `900ml`).
3. Se **os dois** títulos têm tokens de modelo/medida e os conjuntos são
   **diferentes**, são produtos diferentes, sem olhar o resto. Exemplos:
   "Galaxy S24 128GB" × "256GB", "Smartwatch D20" × "Y68" e "Ração 15kg" ×
   "10,1kg".
4. Nos outros casos (conjuntos iguais, ou só um título tem tokens desse tipo)
   vale a similaridade de Jaccard entre as palavras. A partir de
   `NEAR_DUPLICATE_THRESHOLD` (padrão 0,5), é duplicado.

A calibração está em `tests/test_dedup.py`: são 11 pares que devem ser
duplicados e 12 que não devem. O teste falha se algum cair do lado errado.
Ao mudar a regra ou o limiar, acrescente pares reais à tabela.

## Limitações (intencionais)

- **Só a cor diferente conta como duplicado.** "Garrafa Inox 500ml Preta" ×
  "Branca" não tem token de modelo que as diferencie. É a mesma oferta em outra
  cor, e postar as duas encheria o canal com o mesmo produto.
- **O título pode não informar a variante.** Sem número no título, duas
  variantes parecem iguais. O custo é perder um post, nunca postar errado.
- **Ordem e quantidade contam como modelo.** "Kit 3 potes" × "Kit 5 potes"
  são produtos diferentes, e "Tênis 40" × "42" também (tamanhos diferentes).

Na primeira semana em produção, observe o log `[SKIP] Quase duplicado`. Se
estiver cortando ofertas boas, acrescente o par à tabela de calibração antes de
ajustar o limiar.
