# Recovery data: storage and access boundaries

Recoverability requires retaining source material. Context Receipt indexes,
Context Commits, and compression-recovery records can contain exact source code,
prompts, paths, and secrets present in their inputs. A digest is an integrity
check, not encryption, identity verification, or proof of answer correctness.

## Locate the data before sharing or deleting it

| Surface | Location and behavior |
| --- | --- |
| Context Receipts | `.entroly/receipts/` at the repository root discovered by upward search, bounded by `.git`; explicit output paths may differ. |
| Context Commits | `.entroly/context-commits/` under the selected workspace; inspect the path reported by the command. |
| `entroly compress` / `recover` | Explicit `--store`, otherwise `ENTROLY_DIR/recovery.json`, otherwise `~/.entroly/checkpoints/<cwd-hash>/recovery.json`. If the home checkpoint directory is unwritable, the checkpoint resolver can fall back under the OS temporary directory. Records are bound to the directory `entroly compress` ran in: run `entroly recover` from that directory (its original path after a move or rename). |
| SDK / proxy recovery | The caller's configured store and scope. In-memory stores do not survive process exit. |
| Other local state | Vaults, checkpoints, ledgers, logs, telemetry queues, and backups have separate paths and policies. Deleting a project's `.entroly/` does not erase all of these. |

Use a private, operator-controlled directory. Keep recovery artifacts out of Git,
public issue attachments, shared build outputs, and unreviewed diagnostic bundles.
Do not ingest credentials merely because a secret scanner exists: exact recovery
intentionally preserves inputs and cannot also promise to redact every original.

## What the store enforces

Context Receipt JSON, text reports, latest pointers, and Context Commit JSON written
through `context_receipts.store` use a temporary file in the destination directory,
flush and fsync it, and atomically replace the destination. A failed replacement
preserves the previous artifact. This is per-file atomicity, not a transaction
across all receipt artifacts or a guarantee against every power-loss scenario.

On POSIX, new artifact files use mode `0600`, and directly created store directories
use `0700`. Existing directories and intermediate parents retain their permissions.
On Windows, files inherit the parent directory's ACL; Entroly does not provision a
new Windows access-control policy. Inspect that ACL before storing sensitive data.
Final-component symlink destinations are rejected; parent paths must still be
trusted. This is not a sandbox against malicious filesystem changes by another
process with write access to the parent directory.

The compression-retrieval store (`entroly compress`, proxy and session rescue)
writes its file with mode `0600` and creates a missing store directory with
`0700`; if the home checkpoint directory is unwritable, the temporary-directory
fallback is announced with a warning. The compression-retrieval API separately validates scope and content integrity.
Scope filtering prevents accidental cross-workspace API retrieval; a scope string
is not an OS identity or a secret capability. Anyone who can read the backing
files can read their contents. Use separate service identities and private stores
for different tenants. File permissions alone provide no encryption or protection from a compromised
process running as the same account.

## Optional encryption for Python compression recovery

For a new file-backed Python compression recovery store, install
`cryptography>=42` and set `ENTROLY_RECOVERY_KEY_FILE` to the absolute path
of a separate private file provided by your secret manager. Use one to eight
Fernet keys, one per line, generated with `Fernet.generate_key()`. Keep it
outside the workspace and build context. On POSIX the effective user must own
the file and group and other permissions must be zero. On Windows restrict its
ACL. Losing every valid key makes the data unrecoverable.

The first key encrypts each atomic write. The others only decrypt. To rotate,
stop writers, back up the encrypted data securely, provision the new key first
and retain the old key below it. In a fresh Python process use
`CompressionRetrievalStore(path).rotate_recovery_key()` from
`entroly.compression_retrieval_store_secure`. Reopen and verify recovery with
only the new key before retiring the old one. Include backups in the rotation
plan. Ciphertext counts toward the byte cap.

Without configuration new stores remain plaintext. Existing plaintext stores
are refused when encryption is required. Start a separate store and keep the
original protected until its retention period ends. Encryption covers this
Python store only. Receipts, commits, exports, other runtimes, logs and
backups need separate protection. Authenticated encryption does not prevent
replacement by an older authentic file.

## Retention and deletion

Context Receipts and Context Commits have no automatic expiry policy. Set retention
according to the source data's sensitivity and your need to reproduce a result.
The compression store has a separate byte cap (`ENTROLY_RECOVERY_STORE_MAX_BYTES`);
a byte cap is not time-based deletion. Telemetry's retention limits do not apply to
source recovery records.

To retire recovery material: stop writers, resolve and inspect the actual store
paths, retain any explicitly required evidence in a protected backup, then remove
the intended artifacts using your filesystem's tools. Include configured paths,
home checkpoint stores, temporary fallbacks, backups, and synced copies in that
review. Do not delete a shared store for one project without checking its other
users. Deletion invalidates affected recovery handles; missing recovery material
must be reported as unavailable rather than reconstructed from a guess.

Filesystem deletion does not guarantee forensic erasure on SSDs, snapshots, or
remote backups. Use your disk-encryption and backup-retention controls where needed.
See [Privacy](../PRIVACY.md) for network recipients and telemetry withdrawal.


## Host-authenticated Work Graph acceptance

A trusted host can use `entroly-work --project <worktree> --json
handoff-challenge --handoff-ref <ref>` to read the exact claims for a current
handoff. The host authenticates and authorizes the successor before signing.
Use the existing Entroly Ed25519 attestation format. Sign the challenge object
unchanged plus `issuer`, `issued_at_ms`, and `expires_at_ms` as receipt
fields. The validity interval is at most five minutes.

Run `entroly-work --project <worktree> --json accept-handoff --handoff-ref
<ref> --assertion <file>` from the trusted host with `ENTROLY_HANDOFF_ISSUER`
and `ENTROLY_HANDOFF_PUBLIC_KEY` set to its configured issuer and lowercase
hex Ed25519 public key. Keep key configuration, signing credentials, and the
Work Graph inbox outside the workload's write access. The host supplies the
trust boundary for this command.

The acceptance record binds the successor, exact checkout, handoff and
continuation digests, and current workspace state. A current graph revision
is required. Receipts include the signed validity interval. Unbound source
changes require a fresh handoff. The command
records acceptance. By default it requires revalidation before evidence reuse.
A host that has independently checked a prior passing result and can bind the
complete inputs for the same verification action may include a signed
`verification` object. It holds four lowercase SHA-256 strings without a
prefix. Use `check_sha256` for the action identity, `prior_pass_sha256` for its
immutable passing result, and `prior_inputs_sha256` and
`current_inputs_sha256` for its complete input manifests. The manifests must
cover the command, code and transitive dependencies, test configuration,
toolchain, and relevant environment. Use JSON null for unknown current inputs.

Entroly derives `reuse` only from matching commitments. Missing or changed
inputs produce `rerun`. This applies to the named check and relies on the host
to establish manifest completeness. A consumer must revalidate the acceptance
at the time of use, including its expiry and current workspace. Advisory leases and existing unsigned handoff and review paths remain independent.
