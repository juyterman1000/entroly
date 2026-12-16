'use strict';
// Retired observer: never inspect historical vault or tracking files.
class VaultObserver {
  constructor() { Object.freeze(this); }
  stats() { return {status: 'removed', measurement_available: false, budget: this.budget()}; }
  skills() { return []; }
  gaps() { return []; }
  registry() { return ''; }
  budget() { return {available_usd: 0, total_earned_usd: 0, total_spent_usd: 0, can_evolve: false}; }
}
module.exports = {VaultObserver};
