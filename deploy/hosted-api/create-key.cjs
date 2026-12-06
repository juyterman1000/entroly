'use strict';
// Write secret files, never the bearer key to terminal output. Run outside Git.
const fs = require('node:fs');
const { randomBytes, createHash } = require('node:crypto');
const key = randomBytes(32).toString('base64url');
const hash = createHash('sha256').update(key).digest('hex');
fs.writeFileSync('client.secret.json', JSON.stringify({ api_key: key }) + '\n', { flag: 'wx', mode: 0o600 });
fs.writeFileSync('hashes.secret.json', JSON.stringify([hash]) + '\n', { flag: 'wx', mode: 0o600 });
fs.writeFileSync('api-key.secret.txt', key, { flag: 'wx', mode: 0o600 });
console.log('Created private key and digest files; restrict access and keep them outside Git.');
