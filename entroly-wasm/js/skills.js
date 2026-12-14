'use strict';
// The historical skill store is retired. No query or skill artifact is retained.
function isValidSkillId(skillId) {
  return typeof skillId === 'string' && /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(skillId);
}

class SkillEngine {
  constructor() { Object.freeze(this); }
  createSkill() { return { status: 'removed', measurement_available: false }; }
  listSkills() { return []; }
  benchmarkSkill() { return { status: 'removed', measurement_available: false }; }
  promoteOrPrune() { return { status: 'removed', measurement_available: false }; }
}

module.exports = { SkillEngine, isValidSkillId };
