'use strict';
/**
 * Keep credentials out of anything Entroly reads from a project.
 *
 * Node twin of entroly/secret_guard.py. Both runtimes must produce identical
 * output; tests/test_secret_guard_cross_runtime.py enforces it. The patterns
 * use explicit ASCII classes rather than \s, \w, \d and \b, whose meaning
 * differs between Python and JavaScript.
 *
 * Redaction is a pattern match, not a proof: a secret in an unrecognised
 * format can pass. Matched text is never logged or stored; only the kind and
 * a count are kept. Every pattern is linear in its input (no nested
 * repetition, bounded runs), because this runs on every indexed file.
 */

const REDACTION_POLICY = 'entroly.secret-guard.v2';

const SECRET_FILENAMES = new Set([
  '.netrc', '.npmrc', '.pgpass', '.pypirc', '.git-credentials', '.htpasswd',
  'credentials', 'credentials.json', 'id_dsa', 'id_ecdsa', 'id_ed25519',
  'id_rsa', 'service-account.json',
]);
const SECRET_SUFFIXES = ['.jks', '.key', '.keystore', '.p12', '.pem', '.pfx'];
const TEMPLATE_SUFFIXES = ['.example', '.sample', '.template', '.dist'];

function isSecretFilename(name) {
  const parts = String(name).replace(/\\/g, '/').split('/');
  const base = parts[parts.length - 1].toLowerCase();
  if (SECRET_FILENAMES.has(base) || SECRET_SUFFIXES.some((s) => base.endsWith(s))) return true;
  if (base === '.env' || base.startsWith('.env.')) {
    return !TEMPLATE_SUFFIXES.some((s) => base.endsWith(s));
  }
  return false;
}

const W = 'A-Za-z0-9_';
const SP = ' \\t\\r\\n\\f\\v';
const START = `(?<![${W}])`;
const END = `(?![${W}])`;
// Line boundaries that treat \n and \r alike in both runtimes (CRLF files).
const LINE_START = '(?<![^\\r\\n])';
const LINE_END = '(?=[\\r\\n]|(?![\\s\\S]))';

const TOKEN_RULES = [
  ['private_key', '-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----[\\s\\S]*?-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----'],
  ['anthropic_key', START + 'sk-ant-[A-Za-z0-9_\\-]{20,512}'],
  ['openai_key', START + 'sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\\-]{32,512}'],
  ['stripe_key', START + '(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,256}'],
  ['stripe_webhook_secret', START + 'whsec_[A-Za-z0-9]{24,128}'],
  ['aws_access_key', START + '(?:AKIA|ASIA)(?![0-9A-Z]{9}EXAMPLE' + END + ')[0-9A-Z]{16}' + END],
  ['github_token', START + '(?:gh[pousr]_[A-Za-z0-9]{30,255}|github_pat_[A-Za-z0-9_]{40,255})'],
  ['gitlab_token', START + 'gl(?:pat|ptt|dt|rt)-[A-Za-z0-9_\\-]{20,255}'],
  ['slack_token', START + 'xox[abprs]-[A-Za-z0-9\\-]{10,255}'],
  ['slack_token', START + 'xapp-[0-9]-[A-Za-z0-9\\-]{10,255}'],
  ['slack_webhook', 'hooks\\.slack\\.com/services/[A-Za-z0-9_/]{20,128}'],
  ['discord_webhook', 'discord(?:app)?\\.com/api/webhooks/[0-9]{5,32}/[A-Za-z0-9_\\-]{20,128}'],
  ['google_api_key', START + 'AIza[0-9A-Za-z_\\-]{35}' + END],
  ['google_oauth_secret', START + 'GOCSPX-[A-Za-z0-9_\\-]{20,64}'],
  ['huggingface_token', START + 'hf_[A-Za-z0-9]{30,255}' + END],
  ['npm_token', START + 'npm_[A-Za-z0-9]{36}' + END],
  ['pypi_token', START + 'pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_\\-]{50,512}'],
  ['sendgrid_key', START + 'SG\\.[A-Za-z0-9_\\-]{20,24}\\.[A-Za-z0-9_\\-]{40,50}'],
  ['twilio_key', START + 'SK[0-9a-f]{32}' + END],
  ['mailgun_key', START + 'key-[0-9a-zA-Z]{32}' + END],
  ['digitalocean_token', START + 'do[opr]_v1_[a-f0-9]{64}' + END],
  ['shopify_token', START + 'shp(?:at|ca|pa|ss)_[a-fA-F0-9]{32}' + END],
  ['groq_key', START + 'gsk_[A-Za-z0-9]{40,128}' + END],
  ['xai_key', START + 'xai-[A-Za-z0-9]{40,128}' + END],
  ['perplexity_key', START + 'pplx-[A-Za-z0-9]{40,128}' + END],
  ['replicate_token', START + 'r8_[A-Za-z0-9]{37}' + END],
  ['linear_key', START + 'lin_api_[A-Za-z0-9]{40}' + END],
  ['notion_token', START + '(?:secret_[A-Za-z0-9]{43}|ntn_[A-Za-z0-9]{40,64})' + END],
  ['postman_key', START + 'PMAK-[a-f0-9]{24}-[a-f0-9]{34}' + END],
  ['databricks_token', START + 'dapi[a-f0-9]{32}(?:-[0-9])?' + END],
  ['grafana_token', START + '(?:glsa_[A-Za-z0-9]{32}_[A-Fa-f0-9]{8}|glc_[A-Za-z0-9+/]{32,400}={0,2})'],
  ['supabase_token', START + 'sbp_[a-f0-9]{40}' + END],
  ['vault_token', START + 'hvs\\.[A-Za-z0-9_\\-]{24,255}'],
  ['age_secret_key', START + 'AGE-SECRET-KEY-1[0-9A-Z]{58}' + END],
  ['doppler_token', START + 'dp\\.pt\\.[A-Za-z0-9]{40,64}' + END],
  ['newrelic_key', START + 'NRAK-[A-Z0-9]{27}' + END],
  ['jwt', START + 'eyJ[A-Za-z0-9_\\-]{10,4096}\\.eyJ[A-Za-z0-9_\\-]{10,8192}\\.[A-Za-z0-9_\\-]{10,4096}'],
].map(([kind, source]) => [kind, new RegExp(source, 'g')]);

const URL_PASSWORD = new RegExp(
  START + `[a-z][a-z0-9+.\\-]{0,15}://[^${SP}:/@'"]{1,128}:([^${SP}@/'"]{4,256})@`, 'g');
const AUTH_HEADER = new RegExp(
  START + '(?:[Bb]earer|BEARER|[Bb]asic|BASIC)[ \\t]{1,4}([A-Za-z0-9._~+/\\-]{16,512}={0,2})' + END, 'g');
const AZURE_ACCOUNT_KEY = /AccountKey=([A-Za-z0-9+/]{40,128}={0,2})/g;
// Password=...; / Pwd=... inside a connection string or query string.
const CONN_PASSWORD = new RegExp(
  `(?:(?<=[;"'&?])|${LINE_START})[ \\t]{0,4}` +
  '(?:[Pp][Aa][Ss][Ss][Ww][Oo][Rr][Dd]|[Pp][Ww][Dd])[ \\t]{0,4}=[ \\t]{0,4}' +
  `([^;&'"${SP}(){}<>\\[\\]]{4,256})(?=[;&'"\\r\\n]|(?![\\s\\S]))`, 'g');

const NAME = '(?<![A-Za-z0-9_\\-])([A-Za-z_][A-Za-z0-9_\\-]{0,63})(?![A-Za-z0-9_\\-])';
const ASSIGNED_LITERAL = new RegExp(
  `["']?${NAME}["']?` +
  '([ \\t]{0,8}(?::[ \\t]{0,8}[A-Za-z_][A-Za-z0-9_\\[\\].,| ]{0,80}?=|:=|=|:)[ \\t]{0,8})' +
  `(["'])([^"'${SP}]{8,512})\\3`, 'g');
const ENV_LINE = new RegExp(
  LINE_START + '([ \\t]{0,16}(?:export[ \\t]{1,8})?)([A-Z_][A-Z0-9_]{0,63})=' +
  `([^${SP}#'"$\`]{8,512})[ \\t]*` + LINE_END, 'g');
const CONFIG_LINE = new RegExp(
  LINE_START + '([ \\t]{0,32}(?:-[ \\t]{1,8})?)([A-Za-z_][A-Za-z0-9_\\-]{0,63})' +
  `([ \\t]{0,8}[:=][ \\t]{1,8})([^${SP}#'"]{8,512})[ \\t]*` + LINE_END, 'g');

const CREDENTIAL_WORD = new RegExp(
  '(?:pass(?:word|wd|phrase)?|secret|token|api[_\\-]?key|apikey|access[_\\-]?key|' +
  'secret[_\\-]?key|private[_\\-]?key|client[_\\-]?secret|auth[_\\-]?key|' +
  'credentials?|signing[_\\-]?key|encryption[_\\-]?key|master[_\\-]?key|' +
  'connection[_\\-]?string|conn[_\\-]?str|dsn)$', 'i');

const CREDENTIAL_WORD_AT = new RegExp('^' + CREDENTIAL_WORD.source, 'i');

function isCredentialName(name) {
  // Python's re.search with a $-anchored pattern returns the leftmost start
  // from which the word reaches the end of the name; scan for the same start.
  let start = -1;
  for (let i = 0; i < name.length; i += 1) {
    if (CREDENTIAL_WORD_AT.test(name.slice(i))) { start = i; break; }
  }
  if (start < 0) return false;
  if (start === 0) return true;
  const before = name[start - 1];
  const first = name[start];
  return before === '_' || before === '-' || (/[a-z0-9]/.test(before) && /[A-Z]/.test(first));
}

const PLACEHOLDER = new RegExp(
  '^(?:x{3,}|\\*{3,}|changeme|change[_\\-]?me|replace[_\\-]?me[\\s\\S]*|your[_\\-][\\s\\S]*|' +
  'example[\\s\\S]*|dummy[\\s\\S]*|placeholder[\\s\\S]*|redacted[\\s\\S]*|secret|password|' +
  'passwd|pass|none|null|true|false|undefined|todo|tbd)$', 'i');
const IDENTIFIER_LIKE = [
  // ENV_VAR_NAME: capitals with no digits, or with an underscore.
  /^(?:[A-Z][A-Z_]*|[A-Z][A-Z0-9]*_[A-Z0-9_]*)$/,
  /^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$/,
  /^[a-z]+(?:[_\-][a-z]+)*$/,
  /^(?:https?|wss?|file):\/\//,
  /^\.{0,2}\//,
];
const FORBIDDEN_IN_SECRET = new Set('()[]{}<>`;,'.split(''));
// "$" and "%" are common in real passwords; only template references are code.
const TEMPLATE = /^\$[A-Za-z_]|\$[{(]|\{\{|%\(|^%[sd]$/;
const PLAIN_WORDS = /^[a-z]+(?:[_\-][a-z]+)*$/;
const PASSWORD_NAME = /(?:pass|password|passwd|passphrase)$/i;

function looksSecret(value, name = '', quoted = false) {
  if (value.length < 8 || PLACEHOLDER.test(value) || value.startsWith('[REDACTED:')) return false;
  if (value.includes('...')) return false;
  // Inside quotes a comma belongs to the value; unquoted it starts a list.
  for (const ch of value) {
    if (FORBIDDEN_IN_SECRET.has(ch) && !(quoted && ch === ',')) return false;
  }
  if (TEMPLATE.test(value)) return false;
  if (PLAIN_WORDS.test(value) && PASSWORD_NAME.test(name) &&
      (value.match(/[_\-]/g) || []).length >= 2) {
    return true;
  }
  if (IDENTIFIER_LIKE.some((re) => re.test(value))) return false;
  const hasDigit = /[0-9]/.test(value);
  const hasUpper = /[A-Z]/.test(value);
  const hasLower = /[a-z]/.test(value);
  return hasDigit || (hasUpper && hasLower);
}

/**
 * Replace credential values in text with [REDACTED:<kind>].
 * @param {string} text
 * @returns {{text: string, counts: Object<string, number>, total: number}}
 */
function redactSecrets(text) {
  const counts = {};
  if (!text) return { text, counts, total: 0 };
  const bump = (kind) => {
    counts[kind] = (counts[kind] || 0) + 1;
    return `[REDACTED:${kind}]`;
  };
  for (const [kind, re] of TOKEN_RULES) {
    re.lastIndex = 0;
    text = text.replace(re, () => bump(kind));
  }

  text = text.replace(URL_PASSWORD, (whole, value) => {
    if (/^[0-9]{1,5}\\*$/.test(value) || PLACEHOLDER.test(value)) return whole;
    if (value.startsWith('[REDACTED:') || /[${}<>()]/.test(value)) return whole;
    // A percent-encoded password (p%40ss) is still a password; a bare "%"
    // that is not an escape belongs to a template.
    if (/%(?![0-9A-Fa-f]{2})/.test(value)) return whole;
    // The password is the text between the last ':' before '@' and the '@'.
    const at = whole.length - 1 - value.length;
    return whole.slice(0, at) + bump('url_password') + whole.slice(at + value.length);
  });

  text = text.replace(AUTH_HEADER, (whole, value) => {
    if (!looksSecret(value)) return whole;
    const at = whole.length - value.length;
    return whole.slice(0, at) + bump('authorization_header');
  });

  text = text.replace(AZURE_ACCOUNT_KEY, (whole, value) => {
    const at = whole.length - value.length;
    return whole.slice(0, at) + bump('azure_account_key');
  });

  text = text.replace(CONN_PASSWORD, (whole, value) => {
    if (!looksSecret(value, 'password')) return whole;
    const at = whole.length - value.length;
    return whole.slice(0, at) + bump('connection_string_password');
  });

  text = text.replace(ASSIGNED_LITERAL, (whole, name, separator, quote, value) => {
    if (!(isCredentialName(name) && looksSecret(value, name, true))) return whole;
    // whole ends with: quote + value + quote
    const at = whole.length - 1 - value.length;
    return whole.slice(0, at) + bump('credential_literal') + whole.slice(at + value.length);
  });

  text = text.replace(ENV_LINE, (whole, prefix, name, value) => {
    if (!(isCredentialName(name) && looksSecret(value, name))) return whole;
    const at = prefix.length + name.length + 1;
    return whole.slice(0, at) + bump('credential_literal') + whole.slice(at + value.length);
  });

  text = text.replace(CONFIG_LINE, (whole, prefix, name, separator, value) => {
    if (!(isCredentialName(name) && looksSecret(value, name))) return whole;
    const at = prefix.length + name.length + separator.length;
    return whole.slice(0, at) + bump('credential_literal') + whole.slice(at + value.length);
  });

  let total = 0;
  for (const value of Object.values(counts)) total += value;
  return { text, counts, total };
}

module.exports = {
  REDACTION_POLICY,
  SECRET_FILENAMES,
  SECRET_SUFFIXES,
  isSecretFilename,
  redactSecrets,
};
