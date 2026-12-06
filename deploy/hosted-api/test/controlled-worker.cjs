'use strict';
const { parentPort, workerData } = require('node:worker_threads');
if (workerData.query === 'deadline-test') {
  for (;;) { /* force the parent deadline */ }
} else if (workerData.query === 'crash-test') {
  throw new Error('sensitive-user-content-must-not-leak');
} else {
  parentPort.postMessage({ selected: [{ source: 'selftest' }] });
}
