// Envio NÃO OFICIAL de lotes para um Canal/grupo do WhatsApp via Baileys.
//
// ATENÇÃO: automação não oficial viola os termos do WhatsApp e pode levar ao
// banimento do número. Use um número DEDICADO, nunca o pessoal.
//
// Garantias deste serviço:
//   * desligado por padrão: só age com WHATSAPP_AUTO=true;
//   * só envia lotes que o agente já fechou (arquivos em WA_DIR/outbox);
//   * kill switch: o arquivo WA_DIR/KILL (criado por /wa_off no bot ou por
//     este serviço) bloqueia qualquer envio;
//   * limite diário, intervalo mínimo e janela de horário;
//   * desconexão fatal (logout/ban/restrição) ou erro de envio com cara de ban
//     → cria KILL e avisa o admin (via arquivo em WA_DIR/alerts, que o agente
//     repassa pelo Telegram); nunca reconecta sozinho nesses casos;
//   * um lote nunca é enviado duas vezes (outbox → sending antes de enviar);
//   * logs sem segredos: não registra credenciais, sessão nem texto dos lotes.
import makeWASocket, { useMultiFileAuthState } from '@whiskeysockets/baileys';
import pino from 'pino';
import qrcode from 'qrcode-terminal';

import {
  alert, beat, claim, dirs, isKilled, kill, listOutbox, readState, recoverSending, release, writeResult, writeState,
} from './files.js';
import { backoffSeconds, canSend, classifyDisconnect, FATAL_DISCONNECT, looksLikeBan, recordSend } from './limits.js';

const log = pino({ level: process.env.LOG_LEVEL || 'info', redact: ['creds', 'keys', 'text', 'auth'] });

function intEnv(name, fallback) {
  const v = Number.parseInt(process.env[name] ?? '', 10);
  return Number.isFinite(v) ? v : fallback;
}

const cfg = {
  auto: process.env.WHATSAPP_AUTO === 'true',
  targetJid: (process.env.WHATSAPP_TARGET_JID || '').trim(),
  maxPerDay: intEnv('WHATSAPP_MAX_MESSAGES_PER_DAY', 10),
  minSecondsBetween: intEnv('WHATSAPP_MIN_SECONDS_BETWEEN', 600),
  windowStart: intEnv('POSTING_HOURS_START', 8),
  windowEnd: intEnv('POSTING_HOURS_END', 22),
  timeZone: process.env.TIMEZONE || 'America/Sao_Paulo',
  waDir: process.env.WA_DIR || '/app/data/wa',
  authDir: process.env.WA_AUTH_DIR || '/auth',
  tickSeconds: intEnv('WHATSAPP_TICK_SECONDS', 30),
  maxRetries: intEnv('WHATSAPP_MAX_RECONNECTS', 5),
};

const d = dirs(cfg.waDir);
let sock = null;
let connected = false;
let connecting = false;
let reconnectAttempts = 0;
let busy = false;

function shutdown(reason) {
  // Desliga de vez (até o admin mandar /wa_on): KILL + alerta.
  log.error({ reason }, 'desligando envio automático');
  kill(d, reason);
  alert(d, 'error', `WhatsApp automático DESLIGADO: ${reason}. Revise o número e use /wa_on para religar.`);
  try { sock?.end(undefined); } catch { /* já fechado */ }
  sock = null;
  connected = false;
}

async function connect() {
  if (connecting || sock) return;
  connecting = true;
  try {
    const { state, saveCreds } = await useMultiFileAuthState(cfg.authDir);
    sock = makeWASocket({
      auth: state,
      logger: pino({ level: 'warn' }), // logs internos do Baileys sem conteúdo de mensagens
      markOnlineOnConnect: false,
      syncFullHistory: false,
    });
    sock.ev.on('creds.update', saveCreds);
    sock.ev.on('connection.update', ({ connection, lastDisconnect, qr }) => {
      if (qr) {
        log.warn('pareamento necessário: escaneie o QR abaixo com o número DEDICADO (WhatsApp > Aparelhos conectados)');
        qrcode.generate(qr, { small: true });
      }
      if (connection === 'open') {
        connected = true;
        reconnectAttempts = 0;
        log.info('conectado ao WhatsApp');
      }
      if (connection === 'close') {
        connected = false;
        sock = null;
        const code = lastDisconnect?.error?.output?.statusCode;
        if (classifyDisconnect(code) === 'fatal') {
          shutdown(`${FATAL_DISCONNECT.get(Number(code))} (código ${code})`);
          return;
        }
        reconnectAttempts += 1;
        if (reconnectAttempts > cfg.maxRetries) {
          shutdown(`${reconnectAttempts - 1} reconexões seguidas falharam (último código ${code ?? 'n/d'})`);
          return;
        }
        const wait = backoffSeconds(reconnectAttempts);
        log.warn({ code, attempt: reconnectAttempts, wait }, 'desconectado; reconectando');
        setTimeout(() => { if (!isKilled(d)) connect(); }, wait * 1000);
      }
    });
  } catch (err) {
    log.error({ err: err?.message }, 'falha ao iniciar a conexão');
    sock = null;
  } finally {
    connecting = false;
  }
}

async function sendNext() {
  const files = listOutbox(d);
  if (files.length === 0) return;
  const now = new Date();
  const state = readState(d);
  const decision = canSend(state, now, cfg, 1);
  if (!decision.ok) {
    log.debug({ reason: decision.reason }, 'aguardando para enviar');
    return;
  }
  const file = files[0];
  const batch = claim(d, file);
  if (!batch) return;
  const batchId = batch.batch_id;
  try {
    if (!batch.text || typeof batch.text !== 'string') throw new Error('lote sem texto');
    await sock.sendMessage(cfg.targetJid, { text: batch.text });
    writeState(d, recordSend(state, now, cfg.timeZone, 1));
    writeResult(d, batchId, 'sent');
    log.info({ batchId }, 'lote enviado');
  } catch (err) {
    writeResult(d, batchId, 'failed', String(err?.message ?? err).slice(0, 200));
    if (looksLikeBan(err)) {
      shutdown(`erro de envio com sinal de ban/restrição no lote #${batchId}`);
    } else {
      log.warn({ batchId, err: err?.message }, 'falha ao enviar lote');
      alert(d, 'warning', `Falha ao enviar o lote #${batchId} ao WhatsApp; ele não será reenviado.`);
    }
  } finally {
    release(d, file);
  }
}

async function tick() {
  if (busy) return;
  busy = true;
  try {
    beat(d);
    if (isKilled(d)) {
      if (sock) {
        log.warn('kill switch ativo: encerrando conexão');
        try { sock.end(undefined); } catch { /* ok */ }
        sock = null;
        connected = false;
      }
      return;
    }
    if (!sock && !connecting) {
      await connect();
      return;
    }
    if (connected) await sendNext();
  } catch (err) {
    log.error({ err: err?.message }, 'erro no ciclo');
  } finally {
    busy = false;
  }
}

function main() {
  beat(d);
  if (!cfg.auto) {
    log.info('WHATSAPP_AUTO != true: serviço ocioso (nenhum envio)');
    setInterval(() => beat(d), cfg.tickSeconds * 1000);
    return;
  }
  if (!/@(newsletter|g\.us)$/.test(cfg.targetJid)) {
    shutdown('WHATSAPP_TARGET_JID inválido (use o id do Canal "...@newsletter" ou de um grupo "...@g.us")');
    setInterval(() => beat(d), cfg.tickSeconds * 1000);
    return;
  }
  const stuck = recoverSending(d);
  if (stuck) alert(d, 'warning', `${stuck} lote(s) interrompidos durante o envio: resultado desconhecido, não reenviados.`);
  log.info({ maxPerDay: cfg.maxPerDay, minSecondsBetween: cfg.minSecondsBetween }, 'envio automático ativo');
  tick();
  setInterval(tick, cfg.tickSeconds * 1000);
}

main();
