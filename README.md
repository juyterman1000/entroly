<p align="center">
  <img src="docs/assets/entroly_wordmark.svg" width="820" alt="Entroly">
</p>

<h1 align="center">Entroly · The local-first AI verification and reliability layer</h1>

**Your AI agent says “done.” Can it prove it?**

Give Entroly an approved rule and the file your agent produced. It checks
shipping fees, access permissions or workflow transitions and returns a
receipt showing which rules passed and where the result differed.
[Try a shipping rule with one wrong price](docs/architecture/independent-verification.md#try-it-locally).

**Entroly caught the error 64 checks earlier.** In a synthetic permissions
test, adaptive RSI learned to look for unexpected delete access first. It
worked on **16 of 16 new cases**. All 96 checks still ran, with zero extra
model calls.
[Replay the experiment](#how-adaptive-rsi-changes-the-order-of-checks).

**Can GPT-6.3 Astra or Muse Spark go 4/4 without a hint?** A local 8B model
got the math right, but five extra words broke the JSON. In the [prompt-selection
pilot](#rsi-pilot-on-llama-31-8b), one learned hint took it from **0/4 to 3/4**.
[Take the five-word test](#the-five-word-test) · [Share your score](https://github.com/juyterman1000/entroly/discussions)

<p align="center">Select context for coding agents and LLM apps, recover omitted evidence, check answers
against source, and pick up work in another agent.</p>

**Your agent saw `checkout.py`. The answer was in `tax.py`.**

Where does checkout round the invoice? In this two-file demo, a 20-token budget
leaves out the file with the answer. Entroly’s receipt explains the omission
and lets you recover the exact line from a temporary local store.

[Download the Python demo](examples/missing_line_demo.py?raw=true) and run it
from the download folder. No API key, agent, or access to your code required.

```bash
python -m pip install "entroly==1.0.94"
python missing_line_demo.py
```

Look for `Omitted: tax.py (budget_limit)`, then `Recovered tax.py exactly`.
The recovered line is `return round(subtotal * (1 + rate), 2)`.
[Try it on your own code](#install).

**On this repository**, Entroly 1.0.93 recovered **9,469 of 9,469 omitted code
chunks** byte for byte. The native SDK test used 340 files, a 256-token budget
per file, known chunk IDs and a local store about 5.1 times the source size.
[Rerun the test](docs/benchmarks/source-recovery.md) or inspect the
[results for each file](benchmarks/results/source_recovery.json).

<p align="center">
  <b><a href="docs/assets/proof_local.mp4">Watch the local demo</a> · <a href="#quickstart--by-how-you-work">Connect your agent</a> · <a href="docs/agent-continuity.md">Resume interrupted work</a> · <a href="#benchmarks">Review the benchmarks</a></b>
</p>

<p align="center">
  <a href="docs/assets/proof_local.mp4"><img src="docs/assets/proof_local.gif" width="700" alt="Terminal demo of local indexing, token-budget selection, and exact source recovery"></a>
</p>

<p align="center">
  <sub>Open source. Works through VS Code, Claude Code, Cursor, Codex, OpenClaw, GitHub Copilot, Aider, and OpenAI/Anthropic-compatible apps.</sub>
</p>

<p align="center">
  <a href="https://marketplace.visualstudio.com/items?itemName=entroly.entroly-vscode"><img src="https://img.shields.io/visual-studio-marketplace/v/entroly.entroly-vscode?label=VS%20Code&color=007acc&logo=visualstudiocode" alt="VS Code Extension"></a>
  <a href="https://pypi.org/project/entroly/"><img src="https://img.shields.io/pypi/v/entroly?color=blue&label=PyPI" alt="Entroly on PyPI"></a>
  <a href="https://www.npmjs.com/package/entroly"><img src="https://img.shields.io/npm/v/entroly?color=red&label=npm" alt="Entroly on npm"></a>
  <a href="https://pypistats.org/packages/entroly"><img src="https://img.shields.io/pypi/dm/entroly?color=blueviolet&label=PyPI%20downloads" alt="Entroly on PyPI downloads"></a>
  <a href="https://www.npmjs.com/package/entroly"><img src="https://img.shields.io/npm/dm/entroly?color=orange&label=npm%20downloads" alt="Entroly on npm downloads"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green" alt="Apache-2.0 license"></a>
  <a href="benchmarks/results/receipt_fragment_fidelity_default.json"><img src="https://img.shields.io/badge/Source_spans-5%2C117%2F5%2C117_verified-0A7B83" alt="Repository artifact: 5,117 of 5,117 native source spans passed fidelity checks"></a>
  <a href="benchmarks/results/receipt_public_integrity.json"><img src="https://img.shields.io/badge/SDK_recovery-13%2F13_exact-blueviolet" alt="13 of 13 public SDK recovery probes exactly matched their source spans"></a>
  <a href="https://github.com/juyterman1000/entroly"><img src="https://img.shields.io/github/stars/juyterman1000/entroly?style=social" alt="Entroly GitHub stars"></a>
  <a href="https://github.com/juyterman1000/entroly/actions"><img src="https://img.shields.io/github/actions/workflow/status/juyterman1000/entroly/ci.yml?label=CI" alt="CI status"></a>
  <a href="https://github.com/juyterman1000/entroly/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22"><img src="https://img.shields.io/badge/contributions-welcome-brightgreen" alt="Contributions welcome"></a>
  <a href="https://lobehub.com/mcp/juyterman1000-entroly"><img src="https://lobehub.com/badge/mcp/juyterman1000-entroly" alt="LobeHub MCP"></a>
</p>

<p align="center">
  <b>English · <a href="docs/i18n/README.zh.md">简体中文</a> · <a href="docs/i18n/README.zh-TW.md">繁體中文</a> · <a href="docs/i18n/README.ja.md">日本語</a> · <a href="docs/i18n/README.ko.md">한국어</a> · <a href="docs/i18n/README.es.md">Español</a> · <a href="docs/i18n/README.hi.md">हिन्दी</a> · <a href="docs/i18n/README.fr.md">Français</a> · <a href="docs/i18n/README.de.md">Deutsch</a> · <a href="docs/i18n/README.pt-BR.md">Português</a> · <a href="docs/i18n/README.it.md">Italiano</a> · <a href="docs/i18n/README.tr.md">Türkçe</a> · <a href="docs/i18n/README.vi.md">Tiếng Việt</a> · <a href="docs/i18n/README.id.md">Bahasa Indonesia</a> · <a href="docs/i18n/README.pl.md">Polski</a> · <a href="docs/i18n/README.nl.md">Nederlands</a> · <a href="docs/i18n/README.th.md">ไทย</a> · <a href="docs/i18n/README.sv.md">Svenska</a> · <a href="docs/i18n/README.cs.md">Čeština</a> · <a href="docs/i18n/README.tl.md">Tagalog</a> · <a href="docs/i18n/README.ro.md">Română</a></b>
</p>

<p align="center">
  <b><a href="#what-is-entroly-in-plain-english">What is it?</a> · <a href="#install">Install</a> · <a href="#quickstart--by-how-you-work">Quickstart</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#common-questions">Questions</a> · <a href="CONTRIBUTING.md">Contribute</a></b>
</p>

---

## What is Entroly? (in plain English)

Entroly checks AI work against rules and source evidence. It also provides
token-efficiency tooling for AI coding agents and LLM apps. Its
Context Assurance layer selects evidence within a token budget. Context Receipts
record what was kept, what was omitted, and why. A receipt provides a handle to recover the
exact original bytes from content-addressed evidence while the referenced local
store and source bytes remain available. You can try recoverable context compression
on your own repository and keep your existing model and agent setup.

<p align="center">
  <img src="docs/assets/entroly-demo.svg" alt="Entroly context selection and receipt workflow illustration" width="820">
</p>

| What you need | How Entroly helps |
|---|---|
| **Fit the right code into your context budget** | Select evidence, inspect the receipt, and recover omitted source from the local store. [Try context selection](#see-it-work-in-30-seconds). |
| **Check an answer against the source** | WITNESS flags claims to review against the evidence. Exact recovery lets you compare the original bytes. [See verification scores](#benchmarks). |
| **Pick up where another agent stopped** | Reconstruct unfinished work from repository evidence and review the recovered state. [Try agent continuity](docs/agent-continuity.md). |
| **Manage model input costs** | Smaller requests can reduce input cost when routed through Entroly. Results depend on the workload and provider cache. [See the benchmarks](#benchmarks). |
| **Use your existing metrics stack** | An optional OpenTelemetry bridge exports provider token/cache counters and catalog-priced cost without prompt content. Requires 1.0.93 or later. [Configure provider usage metrics](docs/provider-usage-metrics.md). |

The [product guide](docs/product-surface.md) covers local memory, the provider
gateway, privacy controls, and the available integrations.

**How does it connect?** Verified prompt hooks run before the model plans.
MCP hosts can call Entroly as a tool. For API traffic, route requests through
the Entroly proxy. Run `entroly activation status --json` to see which
integration handled the latest task.

Using several hosts in one project? Version 1.0.93 and later support
`entroly activation status --host codex --json` and per-host `host_states`
summaries. Check each host’s receipt and timestamp in the
[multi-agent setup guide](docs/agent-continuity.md#check-each-host-before-sharing-work).

Building a multi-agent harness? Inspect Work Graph and native memory bindings
with `entroly capabilities --json`, then use the existing context bridge and
budget controller. Shared allocations respect their global token cap and
reserve child quotas within the parent’s budget. These local planning controls
work alongside provider billing and operating-system isolation.
[Runtime contracts and validation](docs/multiagent-runtime-contracts.md).

**Do I need to pay for anything to try it?** No. The two commands in the
[Install](#install) section below run on your own machine, with no API key, and
show you real numbers on your own project before you connect anything paid.
(Missing native-engine support is reported without downloading packages — see
the note under [Install](#install).)

**Switching coding agents mid-task?** `entroly-work resume` reconstructs
unfinished work from durable repository evidence, even if the previous agent
left no handoff. The receiving agent must review the inferred state and
acknowledge it before claiming work through Entroly. Start with
[`entroly-work --project . --json resume --to-agent codex`](docs/agent-continuity.md);
the [agent continuity guide](docs/agent-continuity.md) shows the complete flow
and how to measure whether it actually saves rediscovery work on your tasks.

---

## Contributing

[Pick a first issue](https://github.com/juyterman1000/entroly/contribute) or
[share your five-word test result](https://github.com/juyterman1000/entroly/discussions).
Start with [development setup and repository layout](CONTRIBUTING.md), then
follow the [architecture](docs/architecture.md), [style guide](docs/STYLE_GUIDE.md),
and [test instructions](CONTRIBUTING.md#run-the-relevant-checks) for the surface
being changed. Source, delivery adapters, and benchmark evidence have different
review requirements; the contributor guide explains their boundaries.

## Install

> **Quickest start** — Pick **Python**. It's the complete version and what
> most people use. The other packages expose different runtime surfaces.
| Platform | Install | What you get |
|---|---|---|
| 🐍 **Python** (pip) — *recommended* | `pip install -U entroly` | Everything: the command-line tool, the server your AI editor talks to, and the code library |
| 📦 **Node / npm** | `npm install -g entroly` | Local Node/WASM CLI; the Python package has a broader CLI, SDK, and proxy surface |
| 🦀 **Rust** (source build) | `cd entroly-core && cargo build --release --bin entroly-rs --features proxy` | One self-contained program, no Python or Node needed |
| 🍺 **Homebrew** | `brew install juyterman1000/entroly/entroly` | The command-line tool on macOS/Linux |
| 🐳 **Docker** | `docker pull ghcr.io/juyterman1000/entroly:latest` | Runs in a container, nothing installed on your machine |

**Prefer a package runner instead of a global install?** These commands use
the same published artifacts in an isolated tool cache:

```bash
# Node or Bun / WASM runtime
npx -y entroly@latest --help
pnpm dlx entroly@latest --help
bunx --bun entroly@latest --help

# Complete Python runtime
uvx --from entroly entroly --help
pipx run --spec entroly entroly --help
```

The Node commands provide the local WASM CLI. The Python commands provide the
complete CLI, SDK, MCP, proxy, verification, and native-engine path described
above. Entroly's release workflow smoke-tests all five runners against the
exact version before a release is considered complete.

**Now check that it worked — free, no API key:**

```bash
cd /your/repo
entroly verify-claims
entroly simulate
```

<sub>Both commands run locally. The first checks the installed features and the
second estimates context reduction on your files. Give `simulate` a task-specific
`--query`. If it reports **Relevance ranking is OFF**, run `entroly doctor`.</sub>

<sub>Runtime package repair is **off by default**. If the native engine is missing,
query-conditioned selection is unavailable and reduction figures are labelled
unearned. Install it explicitly with `python -m pip install -U entroly-core`, call
`entroly.repair()` from Python, or set `ENTROLY_ENABLE_SELF_HEAL=1` to permit
startup repair. This downloads through the configured package index (normally
PyPI). `ENTROLY_NO_SELF_HEAL=1` and `ENTROLY_AIR_GAP=1` override repair consent.
See [Privacy](PRIVACY.md) and [recovery-data security](docs/recovery-data-security.md).</sub>

Extras (`entroly[proxy]`, `entroly[native]`, `entroly[full]`), the standalone
Rust binary, and uninstall steps: [Engine & install options](docs/DETAILS.md#engine--install-options).

Contributing from source? Follow the reproducible
[development setup](CONTRIBUTING.md#development-setup). Local installation and
the normal test suite need no API key; [`.env.example`](.env.example) documents
only optional workspace, offline, provider, and proxy settings.

---
## Quickstart — by how you work

> **Start with the [local check](#install).** `entroly go` registers an MCP
> server for a detected editor and starts a proxy and dashboard. Route API
> traffic through that proxy or use a supported host hook, then verify that
> the integration actually ran. The table below shows the available paths.
| Your situation | Do this | What it gets you |
|---|---|---|
| 🟢 **"I control my app's API base URL."** *(pip / Python user)* | `pip install -U entroly && entroly go` | Starts the local proxy and dashboard; point your app at the displayed URL and check observed requests with `entroly value --json` |
| **"I use Node, not Python."** *(npm user)* | `npm install -g entroly && entroly init` | Node/WASM CLI, dual ESM/CJS + `./edge` WebAssembly SDK, and local MCP setup (`--client`, `--profile minimal`); use Python for the full proxy path |
| **"I want one binary, no runtime."** *(Rust user)* | `cargo build --release --bin entroly-rs --features proxy` (from `entroly-core/`) | A single native program with no dependencies |
| **"I use Claude Code, Codex, Gemini CLI, or VS Code agent plugins."** *(plugin user)* | Install the Entroly plugin/extension for that host, submit one prompt, then run `entroly activation status --json` | A trusted prompt hook performs bounded local selection before planning; a receipt proves the hook ran |
| **"I use Cursor with third-party configs enabled."** | `entroly activation install --host cursor --project .` | Merges a reversible Claude-compatible prompt hook; native Cursor MCP remains advisory |
| **"I use Kiro IDE 1.x or CLI 3.x."** | `entroly activation install --host kiro --project .` | Installs a reversible project `PromptSubmit` hook whose stdout is added to agent context |
| **"I use another MCP host."** | `entroly attach create --client claude --project . --ttl 4h --install` or the client-specific command in the compatibility matrix | Scoped Entroly tools and receipts; the model can still skip MCP unless the host has a verified lifecycle hook |
| **"I'm building my own app in Python."** *(SDK user)* | `from entroly import compress, compress_messages, optimize` | Call it straight from your code, anywhere you assemble a prompt |
| **"I have an API key and my own app."** *(proxy user)* | `entroly proxy` → point `ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL` / `GOOGLE_GEMINI_BASE_URL` at `localhost:9377` | Requests sent through the proxy are eligible for optimization; inspect receipts and provider-observed usage after a real request |
| **"I want fail-closed verification in GitHub Actions."** *(CI user)* | `uses: juyterman1000/entroly@main` with `with: { verify-command: "pytest -q" }` | Runs `entroly verify-claims` and input-traced `entroly-work evidence run`, emitting content-addressed receipts to your workflow summary |

Cursor MCP users can also use this one-click install link (no marketplace
account required): [Add Entroly to Cursor](cursor://anysphere.cursor-deeplink/mcp/install?name=entroly&config=eyJjb21tYW5kIjoibnB4IiwiYXJncyI6WyIteSIsImVudHJvbHktbWNwQDEuMC45NCIsInNlcnZlIl0sImVudiI6eyJFTlRST0xZX05PX0RPQ0tFUiI6IjEiLCJFTlRST0xZX01DUF9QQVNTSVZFIjoiMSIsIkVOVFJPTFlfTUNQX1BST0ZJTEUiOiJwdWJsaWMiLCJFTlRST0xZX01BWF9GSUxFUyI6IjIwMCJ9fQ).

<sub>**Runaway-session rescue — automatic on the proxy, callable everywhere else.**
When a long agent session approaches the provider's context limit, bulky tool
output is compacted in flight: no manual `/compact`, the prompt prefix stays
byte-stable so your warm provider cache survives, and every omitted span is
recoverable. The proxy does it for you because it sees the outbound request.
Anywhere else — pip, SDK, a provider-SDK wrapper, or an MCP host that passes its
transcript — hand the conversation over and get the same policy:
`from entroly import rescue_session`. `entroly capabilities` reports which
protections apply to how you are running. See
[session rescue](docs/session-rescue.md).</sub>

**Why bother:** less unnecessary context reaches the model (lower bill, less
distraction for the model), drops come with receipts and, where a recovery
handle is issued, an exact way back (see what each path keeps below), and you
can prove it — `entroly verify-claims` and `entroly simulate` show real
numbers on your own repo before you connect a paid key.

```python
import json
from entroly import compress, compress_messages, optimize

api_response = json.dumps({"items": [{"id": i, "status": "ok"} for i in range(500)]})
compressed = compress(api_response, budget=2000)   # text in, text out
messages = compress_messages(
    [{"role": "user", "content": "build log:\n" + "step ok\n" * 3000},
     {"role": "user", "content": "Why did the login test fail?"}],
    budget=30000,
)
context = optimize(
    [{"content": "def login(user):\n    return check(user)\n", "source": "auth.py"}],
    budget=8000, query="fix the login bug",
)
```

```bash
entroly compress response.json --out small.json
entroly recover sha256:0b957c79... --out restored.json
```

What is recoverable: `entroly recover` returns the complete original for
JSON, logs, tables/CSV and shell output. For source code, prose documents,
API schemas and chat transcripts it returns only the omitted parts (function
bodies, sentences, turns), without their positions, so keep the original file
if you need it back whole; the compress receipt says which one you got.
`compress()` and `compress_messages()` return text only and keep no recovery
copy; proxy and `rescue_session` compaction store the complete original of
every block they shorten.

Full setup paths for every agent, IDE, and CI use case: [Get started in depth](docs/first-run-trust.md) · [Command reference](docs/DETAILS.md#command-reference).

---
## Integration hub

Use Entroly through an SDK, framework, proxy, MCP server, plugin or agent.
For provider usage comparisons, measure requests routed through Entroly.
Hosted subscription traffic follows the integration path your host supports.

| Direct, tested paths | Guided or bounded paths |
|---|---|
| [Vercel AI SDK middleware](docs/integration-hub.md#vercel-ai-sdk) · [OpenAI SDK](docs/integration-hub.md#openai-sdk) · [Anthropic SDK](docs/integration-hub.md#anthropic-sdk) | [Agno](docs/integration-hub.md#agno) · [Strands Agents](docs/integration-hub.md#strands-agents) · [CrewAI](docs/integration-hub.md#crewai) · [AutoGen](docs/integration-hub.md#autogen) |
| [LangChain](docs/integration-hub.md#langchain) · [LiteLLM](docs/integration-hub.md#litellm) · [MCP](docs/integration-hub.md#mcp) | [Claude Code on Vertex AI](docs/integration-hub.md#claude-code-on-vertex-ai) · [Claude Code on Azure AI Foundry](docs/integration-hub.md#claude-code-on-azure-ai-foundry) |
| [OpenClaw](docs/integration-hub.md#openclaw) · [OpenCode](docs/integration-hub.md#opencode) | [Claude Code in VS Code](docs/integration-hub.md#claude-code-in-vs-code) · [VS Code Copilot](docs/integration-hub.md#vs-code-copilot) · [Grok](docs/integration-hub.md#grok) |

**[Open the complete verified integration and operations hub →](docs/integration-hub.md)**

---
## See it work in 30 seconds

Each recording is generated from a checked-in command that
verifies its source artifact before printing a number.

The first recording above demonstrates SDK import and compression, local
indexing, budgeted selection, and exact source recovery. Run
`entroly verify-claims` to replay those checks offline.

<p align="center">
  <a href="docs/assets/proof_model_recovery.mp4"><img src="docs/assets/proof_model_recovery.gif" width="700" alt="Frozen model-recovery holdout: Entroly 24/24, published baseline 18/24"></a>
</p>
<p align="center">On a frozen 24-case holdout, Entroly answered <b>24/24</b>; a published baseline answered <b>18/24</b> at roughly 1.5x the effective context. <code>python scripts/readme_proof.py model-recovery</code></p>
<p align="center">
  <a href="docs/assets/proof_restart_recovery.mp4"><img src="docs/assets/proof_restart_recovery.gif" width="700" alt="Fresh-seed restart recovery: 66 of 66 payloads recovered byte-exactly"></a>
</p>
<p align="center">Omitted evidence recovered <b>byte-exact</b> after a process restart, 66/66 payloads. <code>python scripts/readme_proof.py restart-recovery</code></p>

[Explore the protocols, sample sizes and raw results](docs/BENCHMARKS.md).

---
## Benchmarks

### How adaptive RSI changes the order of checks

Adaptive RSI runs by default in a configured [verification session](docs/architecture/independent-verification.md).
It learns which group of checks to run first. Each group still runs, and
the approved rules determine the verdict.

In our synthetic access-control test, eight roles could read and write four
resources. Each faulty policy also let one role delete a resource. Entroly
used eight cases to choose a new order and eight more to validate it. We
then compared both orders on 16 new role and resource pairs.

| Result | Fixed order | Adaptive RSI |
|---|---:|---:|
| Median position of the first error on 16 new cases | 80.5 | **16.5** |
| Checks completed per policy | 96 | 96 |
| Faulty policies blocked across the entire run | 33/33 | 33/33 |
| Valid controls accepted | 2/2 | 2/2 |

On all 16 new cases, the first error moved **64 positions earlier** in the
check sequence. We measured position in the scan. Both orders completed the
full scan. When we removed a required read permission, the adaptive order
found it at check 33 versus check 1 for the fixed order. Entroly blocked
the policy and automatically restored the original order.

[Inspect the JSON for every case](benchmarks/results/readme_evidence.json) ·
[Read the experiment](benchmarks/readme_evidence.py) ·
[See the promotion and rollback rules](entroly/verification_order.py)

Run this from a source checkout to repeat the permission checks and verify
the seven saved benchmark summaries offline.

```bash
python -m benchmarks.readme_evidence --check benchmarks/results/readme_evidence.json
```

### What happens when the agent needs a missing line?

In our [source recovery test](docs/benchmarks/source-recovery.md), the Entroly
1.0.93 native SDK recovered 3,371 chunks beyond the receipt's short list.
In separate controls, it detected all 340 changed fragments and withheld
text in all 340 missing-store cases. With this budget, 120 of 340 files
started with an empty selection. To recover a chunk, request it by ID.

### How much smaller did tool output get?

On [four synthetic tool outputs](benchmarks/results/compression_gauntlet.md),
Entroly 1.0.59 reduced weighted input tokens by **95.1%**. External Baseline A
0.31.0 reduced them by **31.4%**. Both retained every predefined evidence
string. This internal comparison used a 1,200-token budget per Entroly tool
block and the same `o200k_base` counter for both systems.
[Inspect the measurements](benchmarks/results/compression_gauntlet.json).

### Did the model still answer correctly?

**50 correct function names in 50 cases, using 79.3% fewer total tokens.**
On the Berkeley Function Calling Simple subset, `gpt-4o-mini` selected the
expected function every time in both runs. Total tokens went from 142,479
to 29,485. [Compare all seven workloads](#accuracy-retention).

**How well does WITNESS flag unsupported answers?** In the
[HaluEval-QA results](benchmarks/results/halueval_qa_faithful.json), local
WITNESS scored **84.92% accuracy on 16,000 held-out decisions**. AUROC was
0.7976 across 20,000 decisions. On a shared 1,200-decision sample, WITNESS
scored 86.58% and the `gpt-4o-mini` judge scored 86.25%.

**Frozen evidence-selection benchmark.** The opt-in PRISM-R selector
retained the answer-bearing passage in **298 of 300 cases** while selecting
1.02 of 16 passages on average. This experiment measures retrieval of the
known answer passage. The paired exact McNemar test against BM25 gave p=0.21875.
[Read the PRISM-R protocol](docs/benchmarks/neural-evidence-frontier.md).

### Read less while keeping the evidence you need

Entroly's `smart_read` MCP tool supports structure views for navigation,
exact line ranges for implementation details, and diffs against a supplied
baseline. An identical repeated read within the same session returns a short
handle. Use `fresh=true` to expand it again.

| Recorded Entroly workload | Result | What was measured |
| --- | --- | --- |
| 20 function-body evidence probes | Signature index 2/20, selected source spans 20/20 | Required exception name present in the delivered text |
| 13 public SDK recovery probes | 13/13 exact recoveries | Recovered bytes matched their original source spans |

These recorded workloads measure evidence presence and source fidelity.
For workflow efficiency, also measure completed-task quality, model turns,
tool-return bytes, cache usage, and elapsed time on the same tasks.
[Inspect the function-body artifact](benchmarks/results/tool_read_evidence.json) ·
[Inspect the SDK artifact](benchmarks/results/receipt_public_integrity.json) ·
[Read modes and measurement guide](docs/tool-read-efficiency.md)

Before measuring a workflow, run `entroly activation status --json` from your
project and inspect its latest receipt and age. For routed provider traffic,
`entroly usage --json` reports recorded usage and spend. Include cache reads,
cache writes, retries, and recovery when comparing costs.
[Activation and cache-cost examples](docs/tool-read-efficiency.md#check-activation-before-a-comparison)

For ongoing monitoring, [export provider usage to your configured OpenTelemetry
meter](docs/provider-usage-metrics.md). Cache reads and writes remain subsets
of input usage; unpriced requests stay visible without a fabricated dollar
amount. Keep the same tasks and quality checks when comparing before and after.

---
## Accuracy Retention

**230 paired examples across seven workloads.** Each row compares the
same examples with and without Entroly using `gpt-4o-mini`. The budget is
the selection target per example. Token counts include input and output
across the whole row. The two score columns count correct answers.

| Benchmark | Budget | Baseline | With Entroly | Total tokens, baseline → Entroly |
|---|---:|---:|---:|---:|
| [Needle in a Haystack](benchmarks/results/needle_accuracy.json) | 2,000 | 20/20 | 20/20 | 216,153 → 1,128 |
| [LongBench HotpotQA](benchmarks/results/longbench_accuracy.json) | 2,000 | 32/50 | 33/50 | 632,617 → 93,006 |
| [Berkeley Function Calling](benchmarks/results/bfcl_accuracy.json) | 500 | 50/50 | 50/50 | 142,479 → 29,485 |
| [SQuAD 2.0](benchmarks/results/squad_accuracy.json) | 100 | 40/50 | 36/50 | 11,643 → 6,542 |
| [GSM8K](benchmarks/results/gsm8k_accuracy.json) | 50,000 | 17/20 | 17/20 | 5,660 → 5,889 |
| MMLU | 50,000 | 17/20 | 17/20 | 1,542 → 1,542 |
| TruthfulQA | 50,000 | 18/20 | 18/20 | 1,712 → 1,712 |

The [replay JSON](benchmarks/results/readme_evidence.json) lists the
counts and source files for all seven workloads under `archived_scores`.
The [offline replay](#how-adaptive-rsi-changes-the-order-of-checks) reads
each saved grade and token count. The [scoring code](bench/accuracy.py)
defines what counts as correct, including function-name matching for BFCL.

### Context Selection Quality

<sub>19-fragment synthetic corpus · 300-token budget · 3 fixture queries · Reproduce: <code>entroly benchmark</code></sub>

| Metric | RAW (Naive FIFO) | TOP-K (local baseline) | **ENTROLY (Knapsack)** |
|---|---|---|---|
| Avg fragments selected | 6.0 | 6.0 | **8.7** |
| Avg module coverage | 3.0 | 3.7 | **8.7** |
| Total SAST catches | 0 | 0 | **3** |

<sub>Entroly selected 8.7 modules on average, including authentication, payments and rate limiting. TOP-K selected 3.7. <a href="BENCHMARKS.md">Explore the methodology →</a></sub>

---

## Research

### The five-word test

**Does one example change your score?** Try GPT-6.3 Astra, Muse Spark or
your usual model. Use two fresh chats with the same model and settings.
Keep each first reply exactly as it came back. Leave JSON mode off.

**A · No hint**

```text
Return only a JSON object. No prose or Markdown.
Shipping costs 475 cents below a subtotal of 6250 cents.
At 6250 cents and above, shipping is free.
Map these four subtotals in cents to the shipping fee in integer cents.
Use exactly these keys: "0", "6249", "6250", "6251".
```

**B · One extra line** — the same kind of example Entroly picked in the pilot.

```text
Return only a JSON object. No prose or Markdown.
Shipping costs 475 cents below a subtotal of 6250 cents.
At 6250 cents and above, shipping is free.
Map these four subtotals in cents to the shipping fee in integer cents.
Use exactly these keys: "0", "6249", "6250", "6251".
Example for a DIFFERENT rule: {"0":200,"5999":200,"6000":0,"6001":0}. Use the current rule.
```

<details>
<summary>Reveal the answer and score both replies</summary>

```json
{"0":475,"6249":475,"6250":0,"6251":0}
```

Each unedited reply must parse as a single JSON object with exactly the four
keys, each appearing once. Otherwise it scores **0/4**. Prose or code fences
fail that check. Ignore key order and whitespace. Give one point per correct
integer fee. The boundary case is `6250`, where free shipping starts.

</details>

[Post your result in Discussions](https://github.com/juyterman1000/entroly/discussions).
Ties count too. How did the example change your result?

```text
Model + version | No hint __/4 → With hint __/4 | What changed?
```

This community challenge scores four values in one reply. The Llama pilot
below scored four separate tasks. GPT-6.3 Astra and Muse Spark are open
challenges for the community.

### RSI pilot on Llama 3.1 8B

**A longer hint led to shorter answers.** We asked a local model to turn
shipping rules into strict JSON. After eight practice tasks, the pilot used
[OnlinePrism](entroly/online_learner.py) weights to choose one of four
prewritten hints based on which answers passed. It picked an example showing
the JSON format with different prices. We froze that choice and tried all
three prompts on the same four new rules.

| Prompt on the four held-out tasks | Strict passes | Input tokens | Output tokens | Total tokens | Time across calls |
|---|---:|---:|---:|---:|---:|
| No hint | 0/4 | 276 | 361 | 637 | 59.640 s |
| Initial fixed hint | 0/4 | 332 | 200 | 532 | 38.140 s |
| **Learned hint** | **3/4** | 388 | 66 | **454** | **22.548 s** |

Compared with the fixed hint, the learned hint used 56 more input tokens
and **67% fewer output tokens**. Across the four held-out tasks, that meant
**14.7% fewer total tokens** and **40.9% less elapsed time**. Including
the eight training calls (1,236 tokens and 121.093 s), the learned approach
used 1,690 tokens and took 143.641 s for training and its four evaluations.

**The fourth answer got the prices right.** Llama put `Here is the JSON output:`
before the opening brace. Those five words made the response invalid JSON,
so the grader rejected it.

<details>
<summary>See every score, setting and calculation</summary>

Each row below shows **input + output tokens** and elapsed seconds for one
held-out task. The grader required bare JSON with the correct schema, fees
and inclusive thresholds. Only the first three learned responses passed.

| Task | No hint | Initial fixed hint | Learned hint |
|---|---:|---:|---:|
| 1 | 69 + 81 · 14.453 s | 83 + 50 · 9.125 s | 97 + 15 · 4.813 s |
| 2 | 69 + 82 · 12.890 s | 83 + 50 · 9.078 s | 97 + 15 · 7.000 s |
| 3 | 69 + 128 · 21.750 s | 83 + 50 · 9.047 s | 97 + 15 · 5.016 s |
| 4 | 69 + 70 · 10.547 s | 83 + 50 · 10.890 s | 97 + 21 · 5.719 s |

- **Run** — Local Llama 3.1 8B (Q4_K_M), temperature 0, 2,048-token context,
  128-token output cap, seed `20261227`. Eight training calls and twelve
  evaluation calls. Each task used the same facts and generation settings
  across the three prompts, in randomized order.
- **Comparison** — Three wins and one tie versus the initial hint
  (two-sided paired sign test, p = 0.25). The two controls used the original
  fixed hint and the bare prompt.
- **Scope** — This recursive self-improvement (RSI) pilot measured the choice
  among four hints for one synthetic task family with one seed. The model
  and learning rule stayed fixed.
- **Replay** — We regraded all 20 saved outputs. Replaying the eight updates with
  [this version of OnlinePrism](https://github.com/juyterman1000/entroly/blob/96bd091daa464b88a0d0d2154ed2b9185baaa3c7/entroly/online_learner.py)
  selected the same hint and matched the weights within `1e-15`. The original
  learner file had a different hash. Times come from the original run.

</details>

### What happens when the pattern changes?

The separate [Closed RSI research preview](docs/closed-rsi-preview.md) tests
file rankings in the background. On a scripted three-file workload, it changed
its ranking rule twice and rolled back once when the pattern changed. It made
**zero extra model calls** and preserved the order delivered to the agent.

Across the 73 reads in the main script, the shadow ranker predicted the first file
**10/73** times versus **0/73** for the original order. Eight of those hits
came in one eight-read stretch. Both scored **32/32** on a separate control.
This opt-in MCP experiment tracks file predictions within one session.

[Inspect every phase](docs/closed-rsi-preview.md#reproduce-locally) or run
`python -m benchmarks.closed_rsi_preview` from a source checkout.

### Other research

Explore the algorithms and follow each link to its implementation.

| Algorithm | What it does | Implementation |
|---|---|---|
| **BIPT** | Byte-level hallucination detection via Kolmogorov-inspired provenance tracing | [`provenance_tracer.py`](entroly/verifiers/provenance_tracer.py) |
| **NKBE** | Nash-KKT multi-agent token budget equilibrium | [`nkbe.rs`](entroly-engine/src/nkbe.rs) |
| **Causal Context Graph** | Intervention-aware fragment feedback learning | [`causal.rs`](entroly-engine/src/causal.rs) |
| **Cognitive Bus** | ISA event routing with KL-divergence priority | [`cognitive_bus.rs`](entroly-engine/src/cognitive_bus.rs) |
| **Resonance Matrix** | Supermodular pairwise fragment value learning | [`resonance.rs`](entroly-engine/src/resonance.rs) |
| **System 1 <> 2** | Dual-process verified-belief bridge (proxy <> vault) | [`coupling.py`](entroly/coupling.py) |

> [Read the full research documentation](docs/RESEARCH.md) · [Cite Entroly](CITATION.cff)
---

## Features

- **Picks first, shrinks second** — it works out which files actually answer your question, *then* compresses them.
- **Gives you the original back, exactly** — anything left out can be restored character-for-character and checked against a fingerprint.
- **Shows its work** — a receipt for every decision: what was kept, what was left out and why, and what risk remains.
- **Fact-checks answers** — compares what the AI said against the evidence it was given, on your machine, without paying for a second AI call.
- **Keeps prompt prefixes stable** — preserves repeated text so providers can reuse cached input.
- **Rescues sessions before they crash** — when a conversation grows too big, it trims recoverable output instead of letting the provider reject the request mid-task.
- **Can route cheap work to cheap models** — optional and fail-closed when uncertain.
- **Cross-agent shared memory** — Claude, Codex, Cursor, and Gemini can read and write the same compressed context store with automatic SimHash deduplication and agent provenance tracking.
- **Output token reduction** — effort-based routing classifies query complexity and steers model verbosity, reducing output tokens alongside input tokens.
- **Shell hook compression** — transparent CLI output compression for git, npm, cargo, docker, pytest, kubectl, and terraform. Preserves errors and warnings, strips progress bars and boilerplate.
- **Image compression** — 40-90% reduction on screenshots and diagrams for vision API calls, with optional OCR text extraction.
- **Failure mining** — `entroly learn --deep` mines session data for recurring failure patterns and writes corrections to CLAUDE.md, .cursorrules, and other agent configs.

Runs as a **CLI**, **Python/TypeScript SDK**, **MCP server**, **HTTP proxy**, or **library import**. Full surface map: **[docs/product-surface.md](docs/product-surface.md)**. Architecture and Rust internals: **[docs/DETAILS.md](docs/DETAILS.md)**.

---
## How Entroly compares

A receipt shows which source passages Entroly kept and which it omitted.
Recovery verifies the original bytes. WITNESS and EICV flag claims for review.
Check the flags against the source to measure false positives and missed claims.

For a fair comparison, hold the task set, model, version, budget and scoring
rule fixed. The TOP-K and FIFO rows above use local reference implementations.
[Compare the recorded runs](docs/BENCHMARKS.md#reading-comparisons).

---
## Works with your stack

Install the public Codex plugin from the Entroly repository:

```console
codex plugin marketplace add juyterman1000/entroly --ref main
codex plugin add entroly@entroly-public
```

Restart Codex, review and trust the hook, then run `entroly activation status
--json` after a task. The marketplace installs the local Node/WASM runtime with
the plugin. The hook runs automatically before planning. Its receipt records
the selected local context or an explicit no-match decision. To measure costs,
compare matched requests using the provider’s usage totals.

Install the same public repository as a Gemini CLI extension:

```console
gemini extensions install https://github.com/juyterman1000/entroly --ref main --consent
```

Restart Gemini CLI after installation. The repository root contains
`gemini-extension.json` and `GEMINI.md`, so the command works without navigating
into an integration subdirectory.

For VS Code or Kiro, download the `entroly-vscode-*.vsix` asset from the latest
[GitHub release](https://github.com/juyterman1000/entroly/releases/latest), then
install it with **Extensions: Install from VSIX** or `code --install-extension`.
The extension is self-contained and does not require an API key.

JetBrains AI Assistant users can add the same server globally at **Settings →
Tools → AI Assistant → Model Context Protocol (MCP)**:

```json
{
  "mcpServers": {
    "entroly": {
      "command": "npx",
      "args": ["-y", "entroly-mcp@1.0.94", "serve"],
      "env": {
        "ENTROLY_NO_DOCKER": "1",
        "ENTROLY_MCP_PASSIVE": "1",
        "ENTROLY_MCP_PROFILE": "public",
        "ENTROLY_MAX_FILES": "200"
      }
    }
  }
}
```

The repository also ships a free, open-source JetBrains plugin that guides this
setup from **Tools → Configure Entroly for AI Assistant**, checks the local
runtime on request, and keeps the evidence boundary visible. See
[`extensions/jetbrains`](extensions/jetbrains/README.md).

MCP marketplace and plugin manifests select the compact `public` profile so
agents see the core context, receipt, continuity, recovery, and verification
tools first. A direct `entroly serve` invocation remains backwards compatible
and exposes the full tool surface. You can choose either behavior explicitly
with `ENTROLY_MCP_PROFILE=public` or `ENTROLY_MCP_PROFILE=full`.

### Cross-agent review from a source checkout

The bundled `entroly-agent-review` skill guides a local Claude-to-Codex (or
other agent) code review. With both agents pointed at the same repository and
local Entroly state, ask the writer to claim the task, use `work_state` to get
its `workstream_id`, and call `work_handoff` for the reviewer. The reviewer uses
`work_pending_handoffs`, `work_resume`, and `work_acknowledge_recovery` before
claiming further work, then independently inspects the diff and calls
`work_record_review`. `work_reviews` reports whether the reviewed source is
still current. Run `work_capabilities` in each host and confirm both report
the intended repository root.

For a source checkout without an MCP client, the
[agent continuity guide](docs/agent-continuity.md#hand-off-to-an-independent-reviewer-from-the-cli)
shows the equivalent `entroly-work` handoff, inbox, and review commands.

If the writer's model budget ends before it calls `work_handoff`, the reviewer
can call `work_resume(to_agent=...)` to obtain a reconstructed no-handoff proof
and current changed-file evidence. It must treat previous-agent intent as
unknown, acknowledge the recovered state, and review the source independently.
Entroly marks this as a reconstruction and attributes the review to the reviewer.

The handoff and review use shared local Work Graph records. They bind a reviewer
statement to Git state and file digests. The host manages reviewer identity,
and the reviewer checks the verdict against the source.

The documented model-provider focus is Anthropic, Google (Gemini), and OpenAI.
Each host connects through its own MCP or extension interface.

| Agent / platform | Path | Status |
|---|---|---|
| Claude Code | Bundled `UserPromptSubmit` hook + scoped MCP | Deterministic after plugin enablement |
| Codex CLI / app | Bundled `UserPromptSubmit` hook + scoped MCP | Deterministic after hook trust |
| Gemini CLI | Bundled `BeforeAgent` hook + scoped MCP | Deterministic after extension enablement |
| OpenClaw | Context-engine plugin + scoped MCP | Native |
| Cursor | Claude-compatible project hook; MCP or proxy fallback | Deterministic only when third-party configs are enabled |
| Kiro IDE 1.x / CLI 3.x | Project `PromptSubmit` hook | Deterministic after project install |
| VS Code / Copilot agent mode | Agent-plugin hook where supported; MCP fallback | Host-version dependent |
| IntelliJ / JetBrains AI | MCP or supported custom endpoint | Advisory until a lifecycle hook is verified |
| GitHub Copilot CLI | MCP (subscription) / proxy (BYOK) | Supported |
| Cortex Code | SDK/library boundary only | Not validated as a wrap target |
| Aider, OpenCode, and 30+ more | Session-scoped OpenAI-compatible proxy | One command |

The host controls hook execution. For provider usage measurements, route
requests through the Entroly proxy. Entroly does not claim interception of GitHub-hosted subscription inference on Copilot’s native path.
[Check your agent’s integration](docs/agent-compatibility.md).

For model-specific details, including Anthropic, Google, and OpenAI metadata, see **[docs/DETAILS.md](docs/DETAILS.md)**.

---
## Where Entroly helps most

Use Entroly for large repositories, long agent sessions, and tasks where
you need to check an answer against evidence. Short prompts that fit the
budget can pass through unchanged. Keep the full model for judgment-heavy work.

---
## More commands

For evidence-led optimization rather than a synthetic savings estimate:

```bash
entroly learn --history --json
entroly learning-history --limit 20
entroly shrink -- pytest -q
entroly trial --experiment checkout-fix --arm baseline -- codex exec "fix the checkout test"
entroly trial --experiment checkout-fix --arm optimized -- codex exec "fix the checkout test"
entroly trial --report checkout-fix
entroly browser https://example.com --query "billing settings"
entroly find docs/product-surface.md --query "exact source evidence" --json
entroly response set evidence --scope project
```

Run one trial arm at a time and alternate baseline and optimized runs.
With at least three matched runs per arm, `entroly trial --report` adds
[small-sample statistics](docs/algorithms/trial-statistics.md). Response
contracts guide the agent’s output. Measure usage from the actual replies.
Browser and command reductions retain local recovery handles and pass through
the original when safety checks require it.

For teams that need to say who an agent is and what it was allowed to do:

```bash
entroly govern status                          # identity, policies, audit chain
entroly govern policy check write --risk high  # evaluate one authorization
entroly govern audit verify                    # exit non-zero on a broken chain
```

Authorization is deny-by-default and every denial names the policy and the reason it gave. `audit verify` checks that recorded entries were not altered after the fact — it does not prove every action was recorded, and `govern status` reports the state of the local control plane only, not an attestation that each agent action passed through it. Identity tokens are unsigned unless `ENTROLY_IDENTITY_KEY` is set, and the credential is never printed.

**Proof bundles: evidence someone else can check.**

```bash
entroly export-proof --sign --format html --out audit.json   # Context Commits + session chain, Ed25519-signed
entroly verify-proof audit.json --public-key <KEY>           # offline; exits non-zero on any change
```

A reviewer recomputes every Context Commit from its own bytes, the session chain, one Merkle root over all evidence, and the signature, with no access to your stores. `verify-proof` says how far that goes: `verified` only when the bundle is signed by the key you supplied, otherwise `signed_unpinned`, `integrity_only` or `invalid`. A bundle shows which context was selected and that omitted context is recoverable; it does not vouch for the model's output, carries no trusted timestamp, and is technical evidence rather than a compliance certification. Details: [proof bundles](docs/proof-bundles.md).

Also available: `entroly memory`, `entroly wrap`, `entroly unwrap`, `entroly serve`, `entroly daemon`, `entroly dashboard`, `entroly demo`, `entroly capabilities`, `entroly ingest`, `entroly select`, `entroly receipt`, `entroly explain`, `entroly context-commit`, `entroly proof`, `entroly benchmark`, `entroly cache`, `entroly ravs`, `entroly perf`, `entroly batch`, `entroly usage`. Full description: [command reference](docs/DETAILS.md#command-reference).

---
## Common questions

<details>
<summary><b>Will this change my code or my files?</b></summary>
<br>
Context selection reads source files. Entroly also writes local indexes, receipts,
recovery data, and configuration when you run the corresponding setup or learning
commands. Review generated agent configuration before enabling it.
</details>

<details>
<summary><b>Does my code get uploaded anywhere?</b></summary>
<br>
Local selection and deterministic verification run on your machine. A configured
cloud provider receives the request, including selected code and prompts. Optional
WITNESS NLI can send evidence and claims to OpenAI. Entroly has no product
telemetry, usage collector, or federation.
Package repair is also opt-in. Read [Privacy](PRIVACY.md) before enabling a network
feature and [recovery-data security](docs/recovery-data-security.md) before sharing
receipts or diagnostic bundles.
</details>

<details>
<summary><b>What if it leaves out something important?</b></summary>
<br>
With receipt-backed compression, `entroly recover` verifies the original
against its recorded digest and length. Keep the local recovery data intact.
Check the answer against the recovered source.
</details>

<details>
<summary><b>How much money will this actually save me?</b></summary>
<br>
Run `entroly simulate` for a free local estimate on your own files. Small
prompts can pass through untouched. For a cost comparison, use matched tasks
and include cache usage, retries and recovery.
</details>

<details>
<summary><b>I'm not a developer. Can I use this?</b></summary>
<br>
If you use Claude Code or Cursor, start with the [local check](#install).
`entroly go` starts a proxy and dashboard and registers detected MCP clients.
Choose the proxy in your client to route model requests through it.
</details>

<details>
<summary><b>Something broke / I'm stuck.</b></summary>
<br>
Run `entroly doctor`. If that doesn't sort it, [open an issue](https://github.com/juyterman1000/entroly/issues) or ask in [Discussions](https://github.com/juyterman1000/entroly/discussions).
</details>

### Cross-agent shared memory

Content-addressed store with SimHash deduplication and BM25 search. Multiple agents (Claude Code, Codex, Cursor) write and query the same knowledge base with provenance tracking.

```python
from entroly import shared_memory_write, shared_memory_search
shared_memory_write("Auth uses JWT with RS256", agent_id="claude-code", tags=["auth"])
results = shared_memory_search("authentication tokens")  # finds it, from any agent
```

### Output token reduction

Through the proxy, post-generation distillation trims filler from answers (on by default; `ENTROLY_DISTILL=0` turns it off). Effort budgets are yours to apply: `entroly.sdk.classify_effort()` and `steer_output()`, and the `steer_output` MCP tool, return a verbosity directive and a `max_tokens` budget (150 for a "yes/no" question, 16,384 for a detailed architecture review). The proxy does not set `max_tokens` on your requests.

### Shell output compression

Command-specific patterns for git, npm, cargo, docker, pytest, kubectl, and terraform strip progress bars, deprecation warnings, and boilerplate while preserving errors and key results. Run a command through it, and the full output stays recoverable through a content-addressed handle:

```bash
entroly shrink -- pytest -q
```

`entroly hook install` in earlier versions appended a block to your shell config that compressed nothing and, in bash, replaced any existing `DEBUG` trap. It now installs nothing; `entroly hook uninstall` removes a block an earlier version added, and `entroly hook status` shows where one remains.

### Failure mining

`entroly learn --deep` mines PRISM feedback, vault beliefs, evolution daemon, and checkpoint data for recurring failure patterns, then generates corrections for agent config files.

---

## Documentation

- **[Benchmarks](docs/BENCHMARKS.md)** — protocols, sample sizes, source files and replay commands.
- **[Context Commit conformance](benchmarks/results/context_commit_conformance.json)** — 128/128 deterministic replay, 576/576 exact recovery, 768/768 tamper detection.
- **[Architecture & internals](docs/DETAILS.md)** — Rust modules, compression pipeline, provenance, command reference.
- **[Agent compatibility](docs/agent-compatibility.md)** — every supported client and its authentication boundary.
- **[Workload guide](docs/limitations.md)** — where Entroly helps and when requests pass through unchanged.
- **[Product surface map](docs/product-surface.md)** — CLI, SDK, MCP, proxy, verification, memory, security.
- **[First-run trust](docs/first-run-trust.md)** — what to run before wiring a paid model key.
- **[Public evidence policy](docs/public-evidence.md)** — claim tiers, benchmark scope, and package links.
- **[AI Cost Optimization Guide](docs/ai-cost-optimization.html)** — how context shaping reduces costs without model degradation.
- **[Model-Triggered Recovery](docs/benchmarks/model-triggered-recovery.md)** — automated omission recovery validation.
- **[Cookbook](docs/cookbook/README.md)** — copy-paste recipes.
- **[Community](https://juyterman1000.github.io/entroly/discord.html)** · **[Discussions](https://github.com/juyterman1000/entroly/discussions)** · **[Issues](https://github.com/juyterman1000/entroly/issues)**

<p align="center"><sub>Apache-2.0 · local-first · no outbound analytics by default</sub></p>
<p align="center"><code>pip install entroly && entroly go</code></p>

<!-- mcp-name: io.github.juyterman1000/entroly -->
