'use strict';
// Durable graph storage is retired. Use a caller-owned WorkGraph for graph math.
class WorkGraphStoreError extends Error {
  constructor(message) { super(message); this.name = 'WorkGraphStoreError'; }
}
class WorkGraphLockTimeout extends WorkGraphStoreError {}
class WorkGraphStateError extends WorkGraphStoreError {}
class WorkGraphStore {
  constructor() { Object.freeze(this); }
  static forRepository() { return new WorkGraphStore(); }
  _removed() { throw new WorkGraphStoreError('Durable Work Graph storage has been removed'); }
  load() { return this._removed(); }
  save() { return this._removed(); }
  submitObservation() { return this._removed(); }
  mutate() { return this._removed(); }
  updateRepository() { return this._removed(); }
  claimWork() { return this._removed(); }
  coordination() { return this._removed(); }
  resume() { return this._removed(); }
  recordContextReceipt() { return this._removed(); }
  recordMemory() { return this._removed(); }
  recordExecutionChain() { return this._removed(); }
  continuationProof() { return this._removed(); }
  reconstructedContinuationProof() { return this._removed(); }
  handoff() { return this._removed(); }
  withLock() { return this._removed(); }
  acquireLock() { return this._removed(); }
  releaseLock() { return this._removed(); }
  loadUnlocked() { return this._removed(); }
  saveUnlocked() { return this._removed(); }
}
module.exports = { WorkGraphLockTimeout, WorkGraphStateError, WorkGraphStore, WorkGraphStoreError };
