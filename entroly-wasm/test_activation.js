const assert = require('assert');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn, execFileSync } = require('child_process');

const {
  activationStatus,
  formatSelectedFragments,
  parseHookInput,
  runHook,
} = require('./js/activation');

function run(command, args, options = {}) {
  return execFileSync(command, args, {
    encoding: 'utf8',
    windowsHide: true,
    ...options,
  });
}

function invokeCli(cliPath, payload, env) {
  return new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      [cliPath, 'activation', 'hook', '--host', 'codex'],
      { env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] },
    );
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', chunk => { stdout += chunk; });
    child.stderr.on('data', chunk => { stderr += chunk; });
    child.on('error', reject);
    child.on('close', code => resolve({ code, stdout, stderr }));
    child.stdin.end(JSON.stringify(payload));
  });
}

async function main() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'entroly-activation-test-'));
  const project = path.join(root, 'project');
  const state = path.join(root, 'state');
  const concurrentState = path.join(root, 'concurrent-state');
  fs.mkdirSync(path.join(project, 'src'), { recursive: true });
  fs.writeFileSync(
    path.join(project, 'src', 'auth.js'),
    'export function verifyToken(token) { return token.length > 20; }\n',
  );
  fs.writeFileSync(
    path.join(project, 'README.md'),
    'Authentication lives in src/auth.js and validates session tokens.\n',
  );
  run('git', ['init', '-q', project]);
  run('git', ['-C', project, 'add', '.']);
  run('git', [
    '-C', project, '-c', 'user.name=Entroly',
    '-c', 'user.email=entroly@example.invalid', 'commit', '-qm', 'init',
  ]);

  assert.deepStrictEqual(parseHookInput('{}'), {});
  assert.throws(() => parseHookInput('[]'), /JSON object/);
  assert.throws(
    () => parseHookInput(JSON.stringify({ prompt: 'x'.repeat(1024 * 1024) })),
    /exceeds 1 MiB/,
  );

  const oversized = 'x'.repeat(32000);
  fs.writeFileSync(path.join(project, 'huge.js'), oversized);
  const delivery = formatSelectedFragments([
    { source: 'file:huge.js', content: oversized, token_count: 8000 },
    { source: 'empty.js', content: '', token_count: 99 },
    { source: 'first.js', content: 'first', token_count: 4 },
    { source: 'second.js', content: 'second', token_count: 5 },
  ], project);
  assert.deepStrictEqual(delivery.sources, ['first.js', 'second.js']);
  assert.strictEqual(delivery.selectedTokens, 9);
  assert.match(delivery.detail, /delivery omitted 2 of 4 selected fragments/);
  assert.match(delivery.detail, /Inspect project file `huge\.js`/);
  assert.match(delivery.context, />\nfirst\n<\/entroly-evidence>/);
  assert.match(delivery.context, />\nsecond\n<\/entroly-evidence>/);
  assert(delivery.context.length <= 32000);
  fs.unlinkSync(path.join(project, 'huge.js'));

  fs.writeFileSync(path.join(root, 'outside.js'), 'secret');
  const unsafeDelivery = formatSelectedFragments([{ source: 'file:../outside.js' }], project);
  assert.strictEqual(unsafeDelivery.context, '');
  assert.match(unsafeDelivery.detail, /Search the project/);
  assert.doesNotMatch(unsafeDelivery.detail, /outside\.js/);

  const prompt = `fix-auth-${crypto.randomBytes(12).toString('hex')}`;
  const session = `session-${crypto.randomBytes(12).toString('hex')}`;
  const payload = {
    hook_event_name: 'UserPromptSubmit',
    prompt,
    session_id: session,
    cwd: project,
  };

  const fake = runHook(payload, {
    host: 'codex',
    stateDir: state,
    selector: () => ({
      status: 'activated',
      sources: ['src/auth.js'],
      context: '<entroly-evidence source="src/auth.js">safe</entroly-evidence>',
      selectedTokens: 4,
      nativeEngine: true,
      detail: 'delivery omitted 1 of 2 selected fragments',
    }),
  });
  assert.match(fake.hookSpecificOutput.additionalContext, /delivery omitted 1 of 2 selected fragments/);
  assert.match(fake.hookSpecificOutput.additionalContext, /status: activated/);
  assert.match(fake.hookSpecificOutput.additionalContext, /src\/auth\.js/);

  assert(!fs.existsSync(state), 'hook must not create state');
  assert.doesNotMatch(fake.hookSpecificOutput.additionalContext, /activation_id|prompt_sha256|session_fingerprint/);
  assert(!fake.hookSpecificOutput.additionalContext.includes(prompt));
  assert(!fake.hookSpecificOutput.additionalContext.includes(session));
  assert.strictEqual(activationStatus(project, state).state, 'unobserved');

  // Existing historical files must be ignored, not replayed or changed.
  fs.mkdirSync(state);
  const legacy = path.join(state, 'legacy.json');
  const old = JSON.stringify({prompt: 'synthetic old prompt', status: 'activated'});
  fs.writeFileSync(legacy, old);
  assert.strictEqual(activationStatus(project, state).activation_events, 0);
  assert.strictEqual(fs.readFileSync(legacy, 'utf8'), old);

  process.env.ENTROLY_DIR = state;
  const real = runHook({ ...payload, prompt: 'Fix token authentication in src auth' }, {
    host: 'codex',
    stateDir: state,
  });
  assert.match(real.hookSpecificOutput.additionalContext, /status: activated/);
  assert.match(real.hookSpecificOutput.additionalContext, /<entroly-evidence/);
  assert.match(real.hookSpecificOutput.additionalContext, /src\/auth\.js/);

  fs.appendFileSync(path.join(project, 'src', 'auth.js'), '// fresh evidence on next call\n');
  const refreshed = runHook({ ...payload, prompt: 'Review token authentication' }, {
    host: 'codex',
    stateDir: state,
  });
  assert.match(refreshed.hookSpecificOutput.additionalContext, /status: activated/);
  assert.deepStrictEqual(fs.readdirSync(state), ['legacy.json']);
  assert.strictEqual(fs.readFileSync(legacy, 'utf8'), old);

  const cliPath = path.join(__dirname, 'js', 'cli.js');
  const concurrentPayload = { ...payload, prompt: 'Locate token authentication' };
  const concurrentEnv = { ...process.env, ENTROLY_DIR: concurrentState };
  const concurrent = await Promise.all(
    Array.from({ length: 4 }, () => invokeCli(cliPath, concurrentPayload, concurrentEnv)),
  );
  for (const result of concurrent) {
    assert.strictEqual(result.code, 0, result.stderr);
    const parsed = JSON.parse(result.stdout);
    assert.strictEqual(parsed.hookSpecificOutput.hookEventName, 'UserPromptSubmit');
  }
  const concurrentStatus = activationStatus(project, path.join(concurrentState, 'activation'));
  assert.strictEqual(concurrentStatus.activation_events, 0);
  assert.strictEqual(concurrentStatus.effective_activation_events, 0);
  assert(!fs.existsSync(concurrentState), 'concurrent calls must not create state');

  const invalid = await invokeCli(cliPath, '{not-json', concurrentEnv);
  assert.strictEqual(invalid.code, 0);
  assert.match(JSON.parse(invalid.stdout).hookSpecificOutput.additionalContext, /failed before parsing/);

  fs.rmSync(root, { recursive: true, force: true });
  console.log('Activation hook tests passed');
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
