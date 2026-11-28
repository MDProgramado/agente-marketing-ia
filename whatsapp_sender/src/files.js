// Troca de dados com o agente Python por arquivos no volume compartilhado.
//
//   WA_DIR/outbox/<lote>.json   escrito pelo agente: só lotes JÁ FECHADOS pelo digest
//   WA_DIR/sending/<lote>.json  movido para cá ANTES de enviar (nunca reenvia)
//   WA_DIR/results/<lote>.json  { batch_id, status: sent|failed|unknown, at, error? }
//   WA_DIR/alerts/<ts>.json     { level, message, at } → o agente repassa ao admin
//   WA_DIR/KILL                 kill switch: existe = não envia nada
//   WA_DIR/state.json           { day, count, lastSentAt } (limites)
//   WA_DIR/heartbeat            healthcheck
import fs from 'node:fs';
import path from 'node:path';

export function dirs(base) {
  const d = {
    base,
    outbox: path.join(base, 'outbox'),
    sending: path.join(base, 'sending'),
    results: path.join(base, 'results'),
    alerts: path.join(base, 'alerts'),
    kill: path.join(base, 'KILL'),
    state: path.join(base, 'state.json'),
    heartbeat: path.join(base, 'heartbeat'),
  };
  for (const p of [d.outbox, d.sending, d.results, d.alerts]) fs.mkdirSync(p, { recursive: true });
  return d;
}

function writeJsonAtomic(file, data) {
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data));
  fs.renameSync(tmp, file);
}

export const isKilled = (d) => fs.existsSync(d.kill);

export function kill(d, reason) {
  writeJsonAtomic(d.kill, { reason, at: new Date().toISOString(), by: 'whatsapp_sender' });
}

export function alert(d, level, message) {
  writeJsonAtomic(path.join(d.alerts, `${Date.now()}-${process.pid}.json`), {
    level, message, at: new Date().toISOString(),
  });
}

export function readState(d) {
  try {
    return JSON.parse(fs.readFileSync(d.state, 'utf8'));
  } catch {
    return { day: null, count: 0, lastSentAt: 0 };
  }
}

export const writeState = (d, state) => writeJsonAtomic(d.state, state);

export function writeResult(d, batchId, status, error) {
  writeJsonAtomic(path.join(d.results, `${batchId}.json`), {
    batch_id: batchId, status, at: new Date().toISOString(), ...(error ? { error } : {}),
  });
}

/** Lotes prontos, em ordem de id. */
export function listOutbox(d) {
  return fs.readdirSync(d.outbox)
    .filter((f) => /^\d+\.json$/.test(f))
    .sort((a, b) => Number.parseInt(a, 10) - Number.parseInt(b, 10));
}

/** Move outbox → sending (reivindica). Retorna o conteúdo ou null. */
export function claim(d, file) {
  const from = path.join(d.outbox, file);
  const to = path.join(d.sending, file);
  try {
    fs.renameSync(from, to);
  } catch {
    return null;
  }
  return JSON.parse(fs.readFileSync(to, 'utf8'));
}

export const release = (d, file) => fs.rmSync(path.join(d.sending, file), { force: true });

/** Lotes que ficaram em "sending" (processo caiu no meio): resultado desconhecido. */
export function recoverSending(d) {
  const stuck = fs.readdirSync(d.sending).filter((f) => f.endsWith('.json'));
  for (const f of stuck) {
    writeResult(d, Number.parseInt(f, 10), 'unknown', 'processo reiniciou durante o envio');
    release(d, f);
  }
  return stuck.length;
}

export const beat = (d) => fs.writeFileSync(d.heartbeat, new Date().toISOString());
