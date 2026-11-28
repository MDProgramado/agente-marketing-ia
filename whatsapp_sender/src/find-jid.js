// Descobre o id (JID) de destino a partir do link de convite. NÃO envia nada.
//   docker compose --profile whatsapp run --rm whatsapp node src/find-jid.js https://whatsapp.com/channel/XXXX
//   docker compose --profile whatsapp run --rm whatsapp node src/find-jid.js https://chat.whatsapp.com/YYYY
// Usa a mesma sessão (/auth); na primeira vez mostra o QR para parear.
import makeWASocket, { useMultiFileAuthState } from '@whiskeysockets/baileys';
import pino from 'pino';
import qrcode from 'qrcode-terminal';

const link = process.argv[2] || '';
const channel = link.match(/whatsapp\.com\/channel\/([A-Za-z0-9]+)/);
const group = link.match(/chat\.whatsapp\.com\/([A-Za-z0-9]+)/);
if (!channel && !group) {
  console.error('Uso: node src/find-jid.js <link do Canal ou do grupo>');
  process.exit(2);
}

const { state, saveCreds } = await useMultiFileAuthState(process.env.WA_AUTH_DIR || '/auth');
const sock = makeWASocket({ auth: state, logger: pino({ level: 'warn' }), markOnlineOnConnect: false });
sock.ev.on('creds.update', saveCreds);
sock.ev.on('connection.update', async ({ connection, qr }) => {
  if (qr) qrcode.generate(qr, { small: true });
  if (connection !== 'open') return;
  try {
    if (channel) {
      // Baileys 6.7.24: newsletterMetadata(type: "invite" | "jid", key) → metadata | null
      const meta = await sock.newsletterMetadata('invite', channel[1]);
      if (!meta?.id) throw new Error('Canal não encontrado para esse link');
      console.log(`WHATSAPP_TARGET_JID=${meta.id}`);
    } else {
      const info = await sock.groupGetInviteInfo(group[1]);
      console.log(`WHATSAPP_TARGET_JID=${info.id}`);
    }
  } catch (err) {
    console.error(`Não consegui resolver o link: ${err?.message}`);
  } finally {
    sock.end(undefined);
    setTimeout(() => process.exit(0), 500);
  }
});
