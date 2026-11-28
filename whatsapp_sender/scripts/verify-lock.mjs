// Confere o package-lock.json antes do `npm ci` (que, por sua vez, confere o
// sha512 de cada pacote baixado contra o lock).
//
// Falha o build se:
//   * a versão ou o hash do Baileys não forem os fixados abaixo;
//   * algum pacote do registry estiver sem integrity sha512;
//   * alguma dependência git não estiver presa a um commit (40 hex);
//   * sharp/jimp (peers opcionais, não usados) aparecerem no lock.
//
// Para atualizar o Baileys: mude a versão no package.json, rode
// `npm install --package-lock-only`, revise o changelog e atualize os valores aqui.
import fs from 'node:fs';

const EXPECTED = {
  '@whiskeysockets/baileys': {
    version: '6.7.24',
    integrity: 'sha512-Ljq7si+gsNIE9d5dP69E99TTQp+BxxPgitWvmZMXExGc1Ctr0SCDLFZmxRLUDC5HB0/Itw5uk+HJeBONrLP99Q==',
  },
};
const FORBIDDEN = ['sharp', 'jimp'];

const lock = JSON.parse(fs.readFileSync(new URL('../package-lock.json', import.meta.url), 'utf8'));
const pkg = JSON.parse(fs.readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
const errors = [];

for (const [name, want] of Object.entries(EXPECTED)) {
  const got = lock.packages[`node_modules/${name}`];
  if (!got) errors.push(`${name} ausente do lock`);
  else {
    if (got.version !== want.version) errors.push(`${name}: versão ${got.version} != ${want.version}`);
    if (got.integrity !== want.integrity) errors.push(`${name}: hash diferente do fixado`);
  }
  if (pkg.dependencies[name] !== want.version) errors.push(`${name}: package.json não fixa ${want.version}`);
}

for (const [key, entry] of Object.entries(lock.packages)) {
  if (!key) continue;
  const resolved = entry.resolved || '';
  if (resolved.startsWith('git')) {
    if (!/#[0-9a-f]{40}$/.test(resolved)) errors.push(`${key}: dependência git sem commit fixo`);
  } else if (!/^sha512-/.test(entry.integrity || '')) {
    errors.push(`${key}: sem integrity sha512`);
  }
  if (FORBIDDEN.some((f) => key.endsWith(`node_modules/${f}`))) errors.push(`${key}: pacote não permitido`);
}

for (const [name, spec] of Object.entries(pkg.dependencies)) {
  if (!/^\d+\.\d+\.\d+$/.test(spec)) errors.push(`${name}: versão não exata (${spec})`);
}

if (errors.length) {
  console.error('verify-lock FALHOU:\n  ' + errors.join('\n  '));
  process.exit(1);
}
console.log(`verify-lock ok: ${Object.keys(lock.packages).length - 1} pacotes conferidos`);
