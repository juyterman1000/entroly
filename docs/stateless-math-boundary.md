# Strict mathematical boundary (initial standalone Rust core)

The new `entroly-math` crate is a separately buildable research core, not
the existing full Entroly distribution and not a replacement for all of its
features yet. It deliberately does not depend on the existing engine or
Python package initializer. A host calls it with numerical observations only.
There is no text, path, identifier, provider credential, JSON payload, callback,
or network interface in its API.

## Threat model and limits

- The crate uses `no_std`, forbids unsafe Rust, has no dependencies, no build
  script, and no heap allocator. It does not own a cache or historical store.
- The host owns inputs, outputs and optional budget scratch. Scratch is
  logically reset after a successful calculation, not securely erased.
  Numeric observations can encode or leak information. The host is responsible
  for their provenance, minimality, lifetime and isolation.
- The crate's source restrictions are not a process sandbox, protection against
  a malicious compiler, hardware side channels, swap, core dumps, or a
  compromised host. No cryptographic security or provider privacy is implied.
- The full distribution still has content-bearing adapters. No release may
  describe it as zero-data on the strength of this isolated crate alone.
- The existing all-language semantic review and runtime privacy gates remain
  unchanged and are required; this work supplies no fabricated attestations.

## Mathematical contracts

The finite-scenario decision and budget primitives mirror the initial Python
stateless math API with a bitmask for selected local ordinals. Costs and losses
are nonnegative bounded integers in caller-defined common units.

For rectangular uncertainty with loss intervals [l_i,u_i], worst-case regret
of action i is max(0, u_i - min_{j != i} l_j). To see this, the regret is the
maximum of zero and L_i - L_j over other actions; its maximum over the box
occurs at L_i=u_i and L_j=l_j for an appropriate rival. A zero-regret result
therefore certifies an action optimal throughout the supplied box. This
requires no probabilities or past observations, but it cannot certify that the
actual workload lies in that box. For correlated uncertainty the box can be
conservative. Complexity O(a^2) time and O(1) auxiliary storage for bounded a.

The mandatory-evidence planner is exact only for additive integer values and
costs. The host must account for serialization, provider tokenization and
other overhead and check final output size. A required set that exceeds the
budget is explicitly infeasible. Cache eligibility is a fail-closed predicate,
not a cache or an independently verified claim.

## Verification and migration

Run `cargo test --offline --locked --manifest-path entroly-math/Cargo.toml`.
CI also checks the dependency graph and compilation for wasm32-unknown-unknown.
The tests compare budget solutions against exhaustive enumeration, interval
certificates against vertex enumeration, and cache eligibility against every
three-valued input combination. These are synthetic checks, not a formal
verification or a real workload benchmark. The WASM check is compilation only,
not a deployed WASM adapter or artifact import audit.

Before broader adoption, inventory every preexisting feature; migrate only
verified mathematical algorithms into this isolated core, maintain explicit
host-owned boundaries, independently review source and binaries, use OS-level
isolation where available, and demonstrate downstream quality and end-to-end
token/latency parity. Historical exact recovery requires surviving information;
personalization requires distinguishing observations. Do not reintroduce a
store or claim either limitation has been removed.
