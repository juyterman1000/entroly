'use strict';

// Source/package regression: the deleted checkpoint implementation must not
// return through CLI, MCP server, or the package entry point.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const read = (name) => fs.readFileSync(path.join(__dirname, name), 'utf8');
assert.equal(fs.existsSync(path.join(__dirname, 'js/checkpoint.js')), false);
assert.equal(JSON.parse(read('package.json')).files.includes('js/checkpoint.js'), false);
for (const file of ['js/server.js', 'js/cli.js', 'index.js']) {
  assert.doesNotMatch(read(file), /\b(?:CheckpointManager|persistIndex|loadIndex|checkpointMgr)\b/);
}
assert.doesNotMatch(read('js/server.js'), /['"](?:checkpoint_state|resume_state)['"]/);
console.log('Legacy WASM checkpoint source and exports are absent');
