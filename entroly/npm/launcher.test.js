const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const launcher = fs.readFileSync(path.join(__dirname, 'index.js'), 'utf8');

function invoke(results, args = [], options = {}) {
  const queue = Array.isArray(results) ? [...results] : [results];
  const wasmPath = Object.prototype.hasOwnProperty.call(options, 'wasmPath')
    ? options.wasmPath
    : null;
  const calls = [];
  const errors = [];
  let exitCode;

  function customRequire(name) {
    assert.equal(name, 'child_process');
    return {
      spawnSync(...call) {
        calls.push(call);
        return queue.length > 1 ? queue.shift() : queue[0];
      },
    };
  }
  customRequire.resolve = (specifier) => {
    if (specifier === 'entroly-wasm/bin/entroly-wasm.js' && wasmPath) {
      return wasmPath;
    }
    const err = new Error(`Cannot find module '${specifier}'`);
    err.code = 'MODULE_NOT_FOUND';
    throw err;
  };

  const context = {
    require: customRequire,
    process: {
      execPath: '/usr/bin/node',
      env: options.env || {},
      argv: ['node', 'index.js', ...args],
      exit(code) {
        exitCode = code;
        throw new Error('process exited');
      },
    },
    console: { error(message) { errors.push(message); } },
  };
  assert.throws(() => vm.runInNewContext(launcher, context), /process exited/);
  return { calls, errors, exitCode };
}

test('forwards arguments and the Python exit status in one launch', () => {
  const { calls, exitCode } = invoke({ status: 7 }, ['serve', '--verbose'], {
    wasmPath: '/pkg/entroly-wasm.js',
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0][0], 'entroly');
  assert.deepEqual(Array.from(calls[0][1]), ['serve', '--verbose']);
  assert.equal(calls[0][2].stdio, 'inherit');
  assert.equal(exitCode, 7);
});

test('falls back automatically to bundled entroly-wasm with serve when Python is absent', () => {
  const { calls, errors, exitCode } = invoke(
    [{ status: null, error: { code: 'ENOENT' } }, { status: 0 }],
    [],
    { wasmPath: '/pkg/entroly-wasm/bin/entroly-wasm.js' },
  );
  assert.equal(calls.length, 2);
  assert.equal(calls[0][0], 'entroly');
  assert.equal(calls[1][0], '/usr/bin/node');
  assert.deepEqual(Array.from(calls[1][1]), ['/pkg/entroly-wasm/bin/entroly-wasm.js', 'serve']);
  assert.equal(errors.length, 0);
  assert.equal(exitCode, 0);
});

test('preserves explicit CLI arguments when falling back to bundled entroly-wasm', () => {
  const { calls, exitCode } = invoke(
    [{ status: null, error: { code: 'ENOENT' } }, { status: 3 }],
    ['serve', '--profile', 'minimal'],
    { wasmPath: '/pkg/entroly-wasm/bin/entroly-wasm.js' },
  );
  assert.equal(calls.length, 2);
  assert.deepEqual(Array.from(calls[1][1]), [
    '/pkg/entroly-wasm/bin/entroly-wasm.js',
    'serve',
    '--profile',
    'minimal',
  ]);
  assert.equal(exitCode, 3);
});

test('explains how to install when both Python and entroly-wasm are absent', () => {
  const { calls, errors, exitCode } = invoke({ status: null, error: { code: 'ENOENT' } });
  assert.equal(calls.length, 1);
  assert.equal(exitCode, 1);
  assert.match(errors.join('\n'), /pip install entroly/);
});

test('reports other launch failures instead of blaming installation', () => {
  const { errors, exitCode } = invoke({ status: null, error: { code: 'EACCES', message: 'permission denied' } });
  assert.equal(exitCode, 1);
  assert.match(errors.join('\n'), /permission denied/);
  assert.doesNotMatch(errors.join('\n'), /pip install entroly/);
});
