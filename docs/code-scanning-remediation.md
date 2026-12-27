# Code-scanning remediation and triage

This change addresses the 52 open alerts reviewed on `main` at commit
`e3d3f42fff2296a3de0d5ce6ee79c6797b594a05` (11 High, 41 Medium).

## Code fixes

- 28 third-party Action references are pinned to verified upstream commit IDs. Existing Dependabot Actions updates remain enabled.
- The nine missing-permissions alerts are addressed by `contents: read` workflow defaults in `ci.yml` and `code-intelligence.yml`. No write scopes were added.
- The entity-extraction expression no longer repeats overlapping punctuation groups. An offline comparison of 142,257 short/generated inputs produced no difference in matches; a long rejected punctuation token is a regression test.
- Badge origin checks use parsed HTTPS origins; logs escape controls and bound field sizes; new vault lock files are owner-only.
- Client trajectory IDs use the standard-library HMAC API and a random per-instance secret. They remain stable within the proxy instance and independent across instances. Anonymous-request behavior is unchanged. This is an internal namespace, not a password verifier. No prompt or provider request field changes.

## Evidence-based false-positive triage

These nine findings have existing guards or are intentionally outside the rule's security context. They require narrow, documented false-positive triage rather than weakening a check or deleting a negative test. The tests below support that determination; they do not prove that every other path in the file is secure.

### Alert [75](https://github.com/juyterman1000/entroly/security/code-scanning/75): Non-security similarity fingerprint

engine._py_simhash uses MD5 only for compatibility with text-similarity fingerprints and explicitly passes usedforsecurity=False. It is not password storage, authentication, or an integrity verifier. Changing this primitive would change persisted similarity fingerprints.

Evidence: `tests/test_native_dedup_defaults.py; source role reviewed; existing fingerprint semantics preserved`.

### Alert [50](https://github.com/juyterman1000/entroly/security/code-scanning/50): Compiler diagnostics, not HTML sanitization

_CARGO_PRESERVE preserves Cargo source-location arrows in shell output. This code does not sanitize or parse untrusted HTML.

Evidence: `tests/test_shell_hook_cli.py; Cargo diagnostic preservation checked in source`.

### Alert [41](https://github.com/juyterman1000/entroly/security/code-scanning/41): Trusted-source test extractor

The test extracts JavaScript from the repository-owned DASHBOARD_HTML constant to exercise panel resilience; it is not an XSS filtering boundary.

Evidence: `tests/test_dashboard_panel_resilience.py`.

### Alert [47](https://github.com/juyterman1000/entroly/security/code-scanning/47): Intentional negative security fixture

test_existing_configured_receipt_dir_permissions_are_not_mutated intentionally creates a temporary 0755 directory and asserts that production code rejects it. Keep this negative security test.

Evidence: `tests/test_openclaw_bridge.py::test_existing_configured_receipt_dir_permissions_are_not_mutated`.

### Alert [36](https://github.com/juyterman1000/entroly/security/code-scanning/36): Environment-variable name, not its secret value

cmd_wrap prints a fixed name from _WRAP_AGENTS and a literal =... placeholder. It never prints the corresponding provider credential at the flagged expression.

Evidence: `tests/test_code_scanning_regressions.py::test_wrap_hints_never_print_a_provider_credential`.

### Alert [37](https://github.com/juyterman1000/entroly/security/code-scanning/37): Environment-variable name, not its secret value

cmd_wrap prints a fixed name from _WRAP_AGENTS when its value is absent. The flagged string contains the environment-variable name, not os.environ.get(key_env).

Evidence: `tests/test_code_scanning_regressions.py::test_wrap_hints_never_print_a_provider_credential`.

### Alert [38](https://github.com/juyterman1000/entroly/security/code-scanning/38): Registered repository allowlist

reindex_repo resolves the candidate and requires exact membership in the canonical registered-repository map. Only the stored registered path reaches auto_index; unregistered paths return False.

Evidence: `tests/test_code_scanning_regressions.py::test_registered_reindex_passes_only_the_allowlisted_path; test_unregistered_path_is_rejected_and_cannot_forge_log_lines; existing tests/test_security_hardening.py`.

### Alert [42](https://github.com/juyterman1000/entroly/security/code-scanning/42): CORS trust guard rejects header controls

do_OPTIONS calls _trusted_request_context before reflecting Origin. _request_origin_is_dashboard rejects control characters and requires the loopback dashboard scheme, hostname, and port.

Evidence: `tests/test_code_scanning_regressions.py::test_cors_guard_rejects_header_controls_and_untrusted_origins; tests/test_dashboard_security.py`.

### Alert [43](https://github.com/juyterman1000/entroly/security/code-scanning/43): Validated or literal CORS origin

The base JSON sender uses a literal localhost origin. SafeDashboardHandler passes Origin only after _request_origin_is_dashboard rejects controls and validates the exact dashboard origin context.

Evidence: `tests/test_code_scanning_regressions.py::test_cors_guard_rejects_header_controls_and_untrusted_origins; tests/test_dashboard_security.py`.

## Full 52-alert disposition

| Alert | Category | Planned disposition |
|---|---|---|
| [#1](https://github.com/juyterman1000/entroly/security/code-scanning/1) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#2](https://github.com/juyterman1000/entroly/security/code-scanning/2) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#3](https://github.com/juyterman1000/entroly/security/code-scanning/3) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#4](https://github.com/juyterman1000/entroly/security/code-scanning/4) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#5](https://github.com/juyterman1000/entroly/security/code-scanning/5) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#6](https://github.com/juyterman1000/entroly/security/code-scanning/6) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#7](https://github.com/juyterman1000/entroly/security/code-scanning/7) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#8](https://github.com/juyterman1000/entroly/security/code-scanning/8) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#9](https://github.com/juyterman1000/entroly/security/code-scanning/9) | Workflow does not contain permissions | Fix: explicit read-only workflow token permissions |
| [#10](https://github.com/juyterman1000/entroly/security/code-scanning/10) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#11](https://github.com/juyterman1000/entroly/security/code-scanning/11) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#12](https://github.com/juyterman1000/entroly/security/code-scanning/12) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#13](https://github.com/juyterman1000/entroly/security/code-scanning/13) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#14](https://github.com/juyterman1000/entroly/security/code-scanning/14) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#15](https://github.com/juyterman1000/entroly/security/code-scanning/15) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#16](https://github.com/juyterman1000/entroly/security/code-scanning/16) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#17](https://github.com/juyterman1000/entroly/security/code-scanning/17) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#19](https://github.com/juyterman1000/entroly/security/code-scanning/19) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#20](https://github.com/juyterman1000/entroly/security/code-scanning/20) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#21](https://github.com/juyterman1000/entroly/security/code-scanning/21) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#22](https://github.com/juyterman1000/entroly/security/code-scanning/22) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#23](https://github.com/juyterman1000/entroly/security/code-scanning/23) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#24](https://github.com/juyterman1000/entroly/security/code-scanning/24) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#25](https://github.com/juyterman1000/entroly/security/code-scanning/25) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#26](https://github.com/juyterman1000/entroly/security/code-scanning/26) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#27](https://github.com/juyterman1000/entroly/security/code-scanning/27) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#28](https://github.com/juyterman1000/entroly/security/code-scanning/28) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#29](https://github.com/juyterman1000/entroly/security/code-scanning/29) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#31](https://github.com/juyterman1000/entroly/security/code-scanning/31) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#32](https://github.com/juyterman1000/entroly/security/code-scanning/32) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#33](https://github.com/juyterman1000/entroly/security/code-scanning/33) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#34](https://github.com/juyterman1000/entroly/security/code-scanning/34) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#35](https://github.com/juyterman1000/entroly/security/code-scanning/35) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#36](https://github.com/juyterman1000/entroly/security/code-scanning/36) | Clear-text logging of sensitive information | Documented false positive: Environment-variable name, not its secret value |
| [#37](https://github.com/juyterman1000/entroly/security/code-scanning/37) | Clear-text logging of sensitive information | Documented false positive: Environment-variable name, not its secret value |
| [#38](https://github.com/juyterman1000/entroly/security/code-scanning/38) | Uncontrolled data used in path expression | Documented false positive: Registered repository allowlist |
| [#40](https://github.com/juyterman1000/entroly/security/code-scanning/40) | Incomplete URL substring sanitization | Fix: Parse badge URLs and require HTTPS, exact hostname, allowed port, and the expected LobeHub badge path. |
| [#41](https://github.com/juyterman1000/entroly/security/code-scanning/41) | Bad HTML filtering regexp | Documented false positive: Trusted-source test extractor |
| [#42](https://github.com/juyterman1000/entroly/security/code-scanning/42) | HTTP Response Splitting | Documented false positive: CORS trust guard rejects header controls |
| [#43](https://github.com/juyterman1000/entroly/security/code-scanning/43) | HTTP Response Splitting | Documented false positive: Validated or literal CORS origin |
| [#44](https://github.com/juyterman1000/entroly/security/code-scanning/44) | Inefficient regular expression | Fix: Refactor the overlapping nested entity-regex repetitions into disjoint slash-delimited segments; preserve the accepted language and existing taint semantics. |
| [#45](https://github.com/juyterman1000/entroly/security/code-scanning/45) | Log Injection | Fix: Bound and repr-escape rejected path values before logging. |
| [#46](https://github.com/juyterman1000/entroly/security/code-scanning/46) | Log Injection | Fix: Bound and repr-escape request targets and exception text before logging. |
| [#47](https://github.com/juyterman1000/entroly/security/code-scanning/47) | Overly permissive file permissions | Documented false positive: Intentional negative security fixture |
| [#48](https://github.com/juyterman1000/entroly/security/code-scanning/48) | Overly permissive file permissions | Fix: Create exclusive lock files with owner-only 0600 permissions. |
| [#49](https://github.com/juyterman1000/entroly/security/code-scanning/49) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#50](https://github.com/juyterman1000/entroly/security/code-scanning/50) | Bad HTML filtering regexp | Documented false positive: Compiler diagnostics, not HTML sanitization |
| [#51](https://github.com/juyterman1000/entroly/security/code-scanning/51) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#53](https://github.com/juyterman1000/entroly/security/code-scanning/53) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#54](https://github.com/juyterman1000/entroly/security/code-scanning/54) | Unpinned tag for a non-immutable Action or reusable workflow | Fix: verified upstream commit pin |
| [#63](https://github.com/juyterman1000/entroly/security/code-scanning/63) | Use of a broken or weak cryptographic hashing algorithm on sensitive data | Fix: Use an ephemeral per-proxy HMAC namespace for client trajectory state, with a fresh instance secret and no retained provider credential. |
| [#75](https://github.com/juyterman1000/entroly/security/code-scanning/75) | Use of a broken or weak cryptographic hashing algorithm on sensitive data | Documented false positive: Non-security similarity fingerprint |

## Validation and closure

The targeted local suite passed: **334 passed, 1 skipped**. A further native/provider/workflow compatibility run passed 123 tests. Python lint and whitespace checks passed. The sdist and wheel built successfully and both passed `twine check`. The suite includes the new security-boundary regressions, existing session-intelligence, vault, daemon, dashboard, proxy, wrap, shell, panel-resilience, OpenClaw, and workflow guards.

The skipped test is an existing environment-dependent test, not an alert suppression. No production route or scanner rule was excluded. A fresh remote CodeQL run and the normal required CI checks must pass before merge. After the merged revision is analyzed, verify that all 43 code-fixed alerts are closed and that only the nine documented false positives were dismissed. Closure is not claimed merely because CI is green.

Rollback: revert this remediation commit through a reviewed PR. Fingerprint compatibility and existing negative tests are preserved; the only changed in-memory namespace lasts for a proxy instance. Do not roll back to mutable Action refs or broader token permissions merely to recover an unrelated test failure.
