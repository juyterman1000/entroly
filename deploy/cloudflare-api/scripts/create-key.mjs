import { randomBytes, createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
const [clientPath, secretsPath] = process.argv.slice(2);
if (!clientPath || !secretsPath) throw new Error('Usage: node scripts/create-key.mjs CLIENT_ENV_FILE CLOUDFLARE_SECRETS_FILE');
const key = randomBytes(32).toString('base64url');
writeFileSync(clientPath, `ENTROLY_API_KEY=${key}\n`, { mode: 0o600, flag: 'wx' });
writeFileSync(secretsPath, JSON.stringify({ ENTROLY_API_KEY_HASHES:
  JSON.stringify([createHash('sha256').update(key).digest('hex')]) }), { mode: 0o600, flag: 'wx' });
console.log('Created client credential and server digest files. No credential was printed.');
