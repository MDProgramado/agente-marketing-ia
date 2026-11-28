// Regras puras (sem rede, sem arquivos) — testadas em test/limits.test.js.

/** Hora local (0-23) em `timeZone`. */
export function localHour(now, timeZone) {
  const h = new Intl.DateTimeFormat('en-US', { timeZone, hour: 'numeric', hourCycle: 'h23' }).format(now);
  return Number(h) % 24;
}

/** Dia local "AAAA-MM-DD" em `timeZone` (para o limite diário). */
export function localDay(now, timeZone) {
  return new Intl.DateTimeFormat('en-CA', { timeZone, year: 'numeric', month: '2-digit', day: '2-digit' }).format(now);
}

/** Janela [start, end) em horas locais; aceita virar a noite; start === end = sempre. */
export function inWindow(now, start, end, timeZone) {
  const hour = localHour(now, timeZone);
  if (start === end) return true;
  if (start < end) return start <= hour && hour < end;
  return hour >= start || hour < end;
}

/**
 * Pode enviar agora? Retorna { ok, reason }.
 * state: { day, count, lastSentAt (ms) }
 * cfg: { maxPerDay, minSecondsBetween, windowStart, windowEnd, timeZone }
 */
export function canSend(state, now, cfg, messages = 1) {
  if (!inWindow(now, cfg.windowStart, cfg.windowEnd, cfg.timeZone)) {
    return { ok: false, reason: 'fora da janela de horário' };
  }
  const today = localDay(now, cfg.timeZone);
  const count = state.day === today ? state.count : 0;
  if (count + messages > cfg.maxPerDay) {
    return { ok: false, reason: `limite diário (${cfg.maxPerDay}) atingido` };
  }
  if (state.lastSentAt && now.getTime() - state.lastSentAt < cfg.minSecondsBetween * 1000) {
    return { ok: false, reason: 'intervalo mínimo entre envios' };
  }
  return { ok: true, reason: '' };
}

/** Atualiza o estado após enviar `messages` mensagens. */
export function recordSend(state, now, timeZone, messages = 1) {
  const today = localDay(now, timeZone);
  const count = state.day === today ? state.count : 0;
  return { day: today, count: count + messages, lastSentAt: now.getTime() };
}

// Códigos de desconexão do Baileys (DisconnectReason). Os "fatais" indicam
// sessão encerrada, conta banida/restrita ou outro aparelho assumindo: nunca
// reconectar sozinho — desligar e avisar o admin.
export const FATAL_DISCONNECT = new Map([
  [401, 'sessão encerrada (logout ou conta banida)'],
  [403, 'acesso proibido (possível ban/restrição)'],
  [411, 'incompatibilidade multi-device'],
  [440, 'sessão substituída por outro aparelho'],
]);

/** 'fatal' (desliga + avisa) ou 'retry' (reconecta com backoff). */
export function classifyDisconnect(statusCode) {
  return FATAL_DISCONNECT.has(Number(statusCode)) ? 'fatal' : 'retry';
}

/** Erro de envio que parece ban/restrição (não adianta tentar de novo). */
export function looksLikeBan(error) {
  const code = Number(error?.output?.statusCode ?? error?.statusCode ?? 0);
  if (FATAL_DISCONNECT.has(code)) return true;
  const msg = String(error?.message ?? '').toLowerCase();
  return /(forbidden|not-authorized|banned|blocked|spam|restricted)/.test(msg);
}

/** Backoff exponencial de reconexão, com teto. */
export function backoffSeconds(attempt, base = 5, max = 300) {
  return Math.min(max, base * 2 ** Math.max(0, attempt - 1));
}
