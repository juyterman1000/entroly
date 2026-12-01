# Responses instruction caching workaround

An open report in the Codex repository describes repeated uncached
`instructions` on GPT-6.2 Sol and Astra. It reports that identical text
inside a leading developer message caches on subsequent requests, and that
cache diagnostics can disagree with the usage counters. The issue contains
raw API and ChatGPT sign-in measurements. OpenAI has yet to acknowledge the
cause in the issue thread reviewed for this change.
[Issue and reported measurements](https://github.com/openai/codex/issues/62312)

Entroly provides an explicit option for clients using its Responses proxy.
This option was added after the 1.0.92 package release. Use a source checkout
containing this change and install it before launching the proxy.

```bash
python -m pip install .
ENTROLY_RESPONSES_INSTRUCTIONS_CACHE_WORKAROUND=1 entroly proxy
```

Route the client's Responses requests through the proxy. On matching
`gpt-6.2-sol` and `gpt-6.2-astra` models, including dated snapshots,
Entroly moves a nonempty string from `instructions` into a leading
`developer` message in `input`. A leading `additional_tools` declaration
retains its position. Instruction whitespace and Unicode are preserved.

The option applies to the configured `api.openai.com` upstream.
Requests using `previous_response_id`, `conversation`, or a named `prompt`
are skipped. Inputs with a system message are skipped to avoid changing
instruction priority. Bypass mode skips this transformation as well.

The response header `X-Entroly-Instructions-Cache-Workaround` reports
`applied` or a skip reason when the option handles a Responses request.
It reports the request-shaping decision. Confirm the actual cache result
using `usage.input_tokens_details.cached_tokens` on repeated requests.
Include uncached input, cached input, output and any cache-write charges
when calculating cost. Keep model, tools and the leading input stable.
[Prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)

Local regression coverage uses a provider stub for buffered and streamed
responses. It checks default behavior, opt-in shaping, bypass, input order,
and preserved request fields. Live cache savings have yet to be measured
through Entroly. [Tests](../tests/test_responses_instructions_cache.py)

Disable the workaround by removing the environment setting or setting it
to `0` and restarting the proxy.
