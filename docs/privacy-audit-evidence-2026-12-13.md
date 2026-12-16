# Privacy audit evidence — 2026-12-13

Baseline commit: `860b95390e99881efb1d58e9b93d6b5e07c453b3`. Partial audit of the learning project; not a certification. Five complete leaf files were inspected and their exact reconstructed bytes checked against Git blob SHA-1 before computing SHA-256 for the manifest. Package initialization, transitive imports and host behavior are separate review targets. No independent human review is claimed.

## Dependency lockfile inspection

Seven tracked lockfiles were inspected at the baseline. Counts include overlapping dependencies between files; they are not unique package counts. Registry entries in Cargo declared 64-character hexadecimal checksums, and npm entries declared integrity strings. These fields are metadata, not verification of downloaded content or privacy.

| File | Git blob | Entries | Registry / local | Missing checksum or integrity |
|---|---|---:|---|---:|
| entroly-core/Cargo.lock | ac601ea8250b4d9872038b284fade810f1d2d25f | 96 | 93 / 3 | 0 |
| entroly-engine/Cargo.lock | 4bc1ef1da21939f1dd7c972cde9bac58450f1c01 | 60 | 59 / 1 | 0 |
| entroly-qccr/Cargo.lock | 06c3652f764a8f8e31d8c3b01fb5ce789e794e92 | 17 | 16 / 1 | 0 |
| entroly-wasm/Cargo.lock | 38d21e4040ea24862cd05082f5dd72e4d1933bca | 53 | 50 / 3 | 0 |
| ui/desktop/Cargo.lock | b543a9f91fee680cbee98977bf589c66092aafde | 10 | 9 / 1 | 0 |
| deploy/cloudflare-api/package-lock.json | 171fdd061165961089b6214b59d2e40870afc896 | 156 | 156 / 0 | 0 |
| extensions/vscode/package-lock.json | 6092b644fd15e643ceaff925d978873ed0c6cb89 | 4 | 4 / 0 | 0 |

All external Cargo sources use crates.io; npm resolved URLs use registry.npmjs.org. The Cloudflare lockfile flags install scripts for esbuild, fsevents and workerd. No tracked Python uv.lock, poetry.lock, Pipfile.lock, requirements*.txt or constraints*.txt was found. The root Python manifest uses version ranges, including native, HTTP/MCP, optional browser and neural components. No resolved Python platform/extras closure has been audited. JetBrains dependencies, deployments, integration packages, action revisions, build hooks, optional dependencies and native artifacts remain open.

## Binary inventory

The baseline tree contains 2,254 blobs; 21 match the configured binary extension filter (19 image/video assets, a Gradle wrapper JAR, an application icon). No tracked .wasm or .so matched this filter. Generated native wheels and WASM modules are separate build outputs. Attempted raw JAR blob retrieval was rejected by the connector's UTF-8-only restriction. No raw binary contents, embedded metadata, archive members, executable imports or release reproducibility have been verified. No binary attestations were added.

## Remaining blockers

Full semantic review is not complete. The manifest contains five AI-reviewed leaf files only. Actual dependency contents and generated release artifacts need independent inspection. Direct provider integrations, background evolution, skill and tuning history, repository analysis caches and other independent I/O paths remain open. Runtime canaries and full CI must execute successfully; no passing result is claimed.

## Runtime canary implementation

Added independent exact-head Python/native and Node/WASM CI jobs. The synthetic probes run in a separate Linux network namespace as the unprivileged runner identity with a minimal environment. strace observes attempted networking, path mutations and extra executable invocations, including denied attempts. Trace contents and child output are not uploaded. Checks include fresh-engine isolation and retired storage interfaces. This covers only the exercised code paths on Linux; it does not prove that all runtime paths or platforms are private. Tests are pending.

Added a live tracer positive control and a build-time evidence collector for tracked binary bytes, archive directory structure, installed native artifact hashes and Linux dynamic imports, WASM import declarations, installed Python package metadata and offline locked Cargo resolution. These outputs are review inputs only; generated dependency and binary evidence has not yet been observed. No dependency or binary review is auto-attested.
