# WhatsApp

Há dois modos. Comece pelo **assistido**; o automático é opcional e só depois
de o resto estar provado.

## 1. Fila assistida (recomendado, sem risco de ban)

O agente monta lotes de ofertas no formato do WhatsApp e manda para **você**
no Telegram. Você copia e cola no Canal do WhatsApp (ou usa "Compartilhar" no
celular). Nada é enviado ao WhatsApp automaticamente.

`.env`:

```
ADMIN_CHAT_ID=123456789        # seu chat privado com o bot (scripts/debug_telegram.py)
WHATSAPP_ENABLED=true
WHATSAPP_DIGEST_SIZE=4         # ofertas por lote (1 a 6)
WHATSAPP_DIGEST_HOURS=9,13,19  # horas locais em que os lotes fecham
```

Fluxo:

1. Cada oferta agendada para o Telegram ganha também um item na fila do
   WhatsApp, com **link curto próprio** (sub_ids `wa-<nicho>-p<id>`). Assim o
   relatório da Shopee separa as vendas do WhatsApp (canal `wa:<nicho>` no
   dashboard) das do Telegram.
2. Nos horários de `WHATSAPP_DIGEST_HOURS`, fecha no máximo um lote por nicho,
   com título e rodapé fixos.
3. O bot te manda o lote num bloco copiável (toque para copiar) e as imagens
   logo abaixo.
4. Depois de postar, responda ao bot: `/feito <número do lote>`.
   O dashboard mostra o que ainda falta postar. `/lotes` lista os pendentes.

Só mensagens vindas do `ADMIN_CHAT_ID` são aceitas pelo bot.

## 2. Envio automático NÃO OFICIAL (opcional, desligado)

> ⚠️ Automação não oficial (Baileys) **viola os termos do WhatsApp** e pode
> **banir o número**. Use um **número dedicado**, nunca o seu pessoal. Comece
> com limites baixos.

Roda no serviço separado `whatsapp` do docker-compose (profile próprio), para
que uma queda ou ban não afete o agente. Ele:

- não recebe o `.env` inteiro (nenhum token do Telegram, Shopee ou OpenRouter)
  e não acessa o banco; troca arquivos com o agente pelo volume `wa_exchange`;
- só envia lotes já fechados pelo digest e entregues a você;
- respeita `WHATSAPP_MAX_MESSAGES_PER_DAY`, `WHATSAPP_MIN_SECONDS_BETWEEN` e a
  janela `POSTING_HOURS_START`/`END`;
- **nunca reenvia** um lote (se o processo cair no meio, o lote fica
  "desconhecido" e você é avisado);
- em logout, ban, restrição, sessão substituída ou reconexões seguidas
  falhando: **desliga sozinho** (cria o kill switch) e te avisa no Telegram;
- tem versão do Baileys fixada (6.7.24) e o hash conferido no build
  (`scripts/verify-lock.mjs` + `npm ci`).

### Ligar

1. `.env`:
   ```
   WHATSAPP_ENABLED=true
   WHATSAPP_AUTO=true
   WHATSAPP_MAX_MESSAGES_PER_DAY=6
   WHATSAPP_MIN_SECONDS_BETWEEN=1800
   ```
2. Parear o número dedicado e descobrir o id do Canal (o número precisa ser
   admin do Canal):
   ```bash
   docker compose --profile whatsapp build whatsapp
   docker compose --profile whatsapp run --rm whatsapp node src/find-jid.js https://whatsapp.com/channel/SEU_CODIGO
   ```
   Escaneie o QR em WhatsApp → Aparelhos conectados. Copie a linha
   `WHATSAPP_TARGET_JID=...@newsletter` para o `.env`.
3. Subir:
   ```bash
   docker compose --profile whatsapp up -d
   docker compose logs -f whatsapp
   ```

### Desligar / religar

- No Telegram: `/wa_off [motivo]`, `/wa_on`, `/wa_status`.
- Ou: `WHATSAPP_AUTO=false` no `.env` e `docker compose --profile whatsapp up -d`.
- Desparear: `docker compose --profile whatsapp down` e apagar o volume `wa_auth`.

### O que não foi testado

Nenhum envio real ao WhatsApp foi feito durante o desenvolvimento. Estão
testados: as regras de limite, janela e classificação de desconexão
(`npm test` em `whatsapp_sender/`) e a ponte de arquivos do lado do agente.
A conexão, o pareamento, o `find-jid.js` e o envio para `@newsletter` dependem
do Baileys e do WhatsApp e só podem ser verificados com o número real.
