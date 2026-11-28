// Testes das regras puras (sem WhatsApp real): node --test
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  backoffSeconds, canSend, classifyDisconnect, inWindow, localDay, looksLikeBan, recordSend,
} from '../src/limits.js';

const TZ = 'America/Sao_Paulo';
const NOON_SP = new Date('2026-11-28T15:00:00Z'); // 12:00 em São Paulo
const cfg = { maxPerDay: 2, minSecondsBetween: 600, windowStart: 8, windowEnd: 22, timeZone: TZ };

test('janela de horário em hora local, inclusive virando a noite', () => {
  assert.equal(inWindow(NOON_SP, 8, 22, TZ), true);
  assert.equal(inWindow(new Date('2026-11-28T06:00:00Z'), 8, 22, TZ), false); // 03:00
  assert.equal(inWindow(new Date('2026-11-28T04:00:00Z'), 20, 2, TZ), true); // 01:00
  assert.equal(inWindow(NOON_SP, 0, 0, TZ), true);
});

test('dia local para o limite diário', () => {
  assert.equal(localDay(new Date('2026-11-29T02:00:00Z'), TZ), '2026-11-28'); // 23:00 do dia 28
});

test('nunca envia fora da janela', () => {
  const r = canSend({ day: null, count: 0, lastSentAt: 0 }, new Date('2026-11-28T06:00:00Z'), cfg);
  assert.deepEqual(r, { ok: false, reason: 'fora da janela de horário' });
});

test('limite diário e intervalo mínimo', () => {
  let state = { day: null, count: 0, lastSentAt: 0 };
  assert.equal(canSend(state, NOON_SP, cfg).ok, true);
  state = recordSend(state, NOON_SP, TZ);
  const in5min = new Date(NOON_SP.getTime() + 5 * 60_000);
  assert.match(canSend(state, in5min, cfg).reason, /intervalo/);
  const in11min = new Date(NOON_SP.getTime() + 11 * 60_000);
  assert.equal(canSend(state, in11min, cfg).ok, true);
  state = recordSend(state, in11min, TZ);
  const in30min = new Date(NOON_SP.getTime() + 30 * 60_000);
  assert.match(canSend(state, in30min, cfg).reason, /limite diário/);
  // Dia seguinte zera a contagem.
  assert.equal(canSend(state, new Date('2026-11-29T15:00:00Z'), cfg).ok, true);
});

test('desconexões fatais desligam; as outras reconectam', () => {
  for (const code of [401, 403, 411, 440]) assert.equal(classifyDisconnect(code), 'fatal');
  for (const code of [408, 428, 500, 515, undefined]) assert.equal(classifyDisconnect(code), 'retry');
});

test('erros de envio com cara de ban', () => {
  assert.equal(looksLikeBan({ output: { statusCode: 403 } }), true);
  assert.equal(looksLikeBan(new Error('not-authorized')), true);
  assert.equal(looksLikeBan(new Error('Account banned for spam')), true);
  assert.equal(looksLikeBan(new Error('Timed Out')), false);
});

test('backoff exponencial com teto', () => {
  assert.deepEqual([1, 2, 3, 4, 10].map((a) => backoffSeconds(a)), [5, 10, 20, 40, 300]);
});
