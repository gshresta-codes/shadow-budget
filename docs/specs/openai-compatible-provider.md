# Spec: OpenAI-compatible model provider for the agent and eval

Branch: `agent-upgrade`. Status: proposed.

## Goal

Let the developer run the Shadow Budget agent and its agent-level eval against a
hosted OpenAI-compatible chat-completions API, mainly the Groq free tier with
`openai/gpt-oss-120b`. Dev iterations then cost nothing and run fast, and Claude
runs are kept for the final numbers. Both providers use the same prompt, tools,
loop limits and trace shape, so a later README table can compare Claude and the
open-weight model on the same cases.

## Scope

In scope
- A provider switch (`SB_PROVIDER=anthropic|openai_compat`) for the agent (`shadow_budget/agent.py`)
  and a separate switch for the eval's LLM judge.
- A small OpenAI-compatible chat client built on `httpx`, with 429 backoff and detection of daily limits.
- An OpenAI-compatible tool-use loop that returns the same `AgentResult` trace as the Claude loop.
- Eval changes: provider and model recorded in result files, token totals, an estimated cost,
  per-case error capture, a clean stop with partial results when a daily limit is hit, and a
  stratified subset option (`--per-category N`).
- Offline unit tests using fakes and `httpx.MockTransport`.
- `docs/AGENT.md`: how to run the free provider.

Out of scope
- Ollama or other local models.
- The README results table. Its numbers will come from real runs later.
- Any change to `evals/cases.jsonl`.
- CI changes that need new secrets. `.github/workflows/*.yml` stay unchanged.
- Using the OpenAI-compatible provider from the web app (`api.py` `/api/ask`). See open question 1.
- Pushing, deploying, merging partial runs across days.

## Requirements

Configuration
- R1. `shadow_budget/config.py` reads these env vars at import time:
  - `SB_PROVIDER`: `anthropic` (default) or `openai_compat`. Any other value raises `ValueError` when the
    client is created, with a message that lists the valid values.
  - `SB_MODEL`: the model name. If unset, the default is `claude-opus-5-5` for `anthropic` (unchanged)
    and `openai/gpt-oss-120b` for `openai_compat`.
  - `SB_OPENAI_BASE_URL`: default `https://api.groq.com/openai/v1`.
  - `SB_OPENAI_API_KEY`: required when a provider is `openai_compat`. No default.
  - `SB_OPENAI_MAX_TOKENS`: the completion limit per request for `openai_compat`, default `4096`
    (see open question 4).
  - `SB_OPENAI_REASONING_EFFORT`: optional. When set, it is sent as `reasoning_effort`. When unset,
    the field is not sent.
  - `SB_JUDGE_PROVIDER`: defaults to the value of `SB_PROVIDER`.
  - `SB_JUDGE_MODEL`: defaults to `claude-opus-5-5` when the judge provider is `anthropic`
    (unchanged), and to the agent model when it is `openai_compat`.
  - The judge uses the same `SB_OPENAI_BASE_URL` and `SB_OPENAI_API_KEY`.
- R2. With no new env vars set, behaviour is the same as today. The Claude request payload is
  byte-for-byte the same, `tests/test_agent_loop.py` passes without edits, and the Docker image
  behaves the same at runtime. The image gains one explicit dependency, `httpx`, which pulls in
  `httpcore` and `certifi` (`anthropic` and `mcp` depend on `httpx2`, not `httpx`). See the deployment notes.

OpenAI-compatible client
- R3. The new module `shadow_budget/openai_compat.py` provides
  `OpenAICompatClient(base_url, api_key, *, timeout=60, max_retries=6, transport=None, sleep=time.sleep)`
  with one method, `chat(payload: dict) -> dict`. It POSTs `payload` to `{base_url}/chat/completions`
  with `Authorization: Bearer <key>` and returns the decoded JSON. It uses `httpx` and nothing else.
- R4. On HTTP 429 the client waits and retries up to `max_retries` times:
  - It waits for `Retry-After` seconds when that header is present. Otherwise it waits for the
    "try again in Xs" value in the error message when one is given. Otherwise it uses exponential
    backoff (2, 4, 8, 16, 32, 60, 60 s, capped at 60 s).
  - If the error body mentions a daily quota (case-insensitive match on `per day`, `PerDay`,
    `(RPD)`, `(TPD)`), or the wait would be more than 120 s, the client does not retry. It raises
    `DailyLimitError` straight away.
  - When the retries run out, it raises `RateLimitError`.
- R5. On HTTP 500, 502, 503 or 504 the client retries up to 2 times with backoff. Any other non-2xx
  response raises `OpenAICompatError(status, message)`. Examples are 400 (including Groq's
  `tool_use_failed`), 401 and 413 (request larger than the TPM limit). `DailyLimitError` and
  `RateLimitError` are subclasses of `OpenAICompatError`. Connection errors and timeouts raise
  `OpenAICompatError` with status `0`.
- R6. The API key never appears in exception messages, logs or result files.

Agent loop
- R7. `agent.ask(question, client=None, model=AGENT_MODEL, effort=AGENT_EFFORT, max_steps=MAX_AGENT_STEPS, provider=AGENT_PROVIDER)`
  keeps its current signature and adds `provider` as the last keyword argument.
  - `provider == "anthropic"` runs today's loop unchanged.
  - `provider == "openai_compat"` runs `_ask_openai_compat`.
  - `agent.make_client(provider)` returns `anthropic.Anthropic()` or an `OpenAICompatClient` built
    from config. If `SB_OPENAI_API_KEY` is missing, it raises a clear error before any request is sent.
- R8. `agent.OPENAI_TOOL_SCHEMAS` is derived from `TOOL_SCHEMAS`, never written by hand. Each tool
  becomes `{"type": "function", "function": {"name", "description", "parameters": input_schema}}`.
  - An `anyOf: [X, {"type": "null"}]` schema is collapsed to `X`. Optional parameters are already
    left out of `required`, so meaning is kept and Gemini's schema subset accepts it.
  - The six tool names and their descriptions are the same as in `TOOL_SCHEMAS`.
- R9. The OpenAI-compatible loop sends:
  - the same `SYSTEM_PROMPT` as a `system` message, then the user question;
  - `tools=OPENAI_TOOL_SCHEMAS` and `tool_choice="auto"`;
  - `max_tokens=SB_OPENAI_MAX_TOKENS`;
  - `reasoning_effort` only when configured;
  - no temperature (the provider default, matching the Claude path).

  It is limited by the same `max_steps`. When the step limit runs out, it produces the same
  `"I ran out of steps..."` answer and `stop_reason="max_steps"`.
- R10. Response handling for `choices[0]`:
  - If `message.tool_calls` is non-empty, whatever `finish_reason` says (some providers return
    `stop` alongside tool calls):
    - Append the assistant turn with only `role`, `content` and `tool_calls`. Provider extras such
      as `reasoning` are dropped.
    - Run every call through the existing `run_tool`.
    - Append one `{"role": "tool", "tool_call_id", "content": json.dumps(out, default=str)}` per call.
    - A missing or empty call `id` is replaced with `call_<step>_<i>`.
  - If `function.arguments` is not valid JSON, or does not decode to an object, nothing crashes:
    - Record `ToolCall(name, {"_raw_arguments": <raw string>}, {"error": "Arguments were not valid JSON: ..."}, is_error=True)`.
    - Send that error back as the tool message and carry on with the loop.
  - `finish_reason == "length"` sets `answer = content + " [truncated]"` and `stop_reason = "max_tokens"`, then stops.
  - `finish_reason == "content_filter"` gives the same answer and stop reason as the Claude refusal path.
  - Otherwise `answer = content.strip()` and `stop_reason = "end_turn"`. If `content` is null, the
    answer is the empty string.
  - Stop reasons map onto the Claude vocabulary: `stop→end_turn`, `tool_calls→tool_use`,
    `length→max_tokens`, `content_filter→refusal`. Existing reporting can then compare runs directly.
- R11. Token accounting:
  - Add `usage.prompt_tokens` and `usage.completion_tokens` to `input_tokens` and `output_tokens`.
  - When `usage` or a field is missing, add 0 rather than raising.
  - `result.model` is the response's `model`, or the requested model when the response has none.
- R12. `AgentResult` gains one field, `provider: str = "anthropic"`, which is set by both loops.
  No existing field is removed or renamed.
- R13. `python -m shadow_budget.agent "..."` works with either provider through `make_client`.

Eval
- R14. `run_eval.py agent` gets its clients from `agent.make_client`: one for the agent provider and
  one for the judge provider. Each case calls `agent.ask(..., client=..., model=..., provider=...)`.
  Scoring logic (`retrieval_hit`, `answer_correct`, `citation_ok`, `numeric_faithfulness`) is unchanged.
- R15. The judge works with both providers:
  - The `anthropic` path is today's code.
  - The `openai_compat` path:
    - sends the same `JUDGE_PROMPT`, plus one line asking for only a JSON object with the
      `JUDGE_SCHEMA` keys;
    - uses `response_format={"type": "json_object"}`;
    - parses the reply. Invalid JSON or missing keys give `{"faithful": None, "unsupported_claims": ["judge returned invalid JSON"]}`.
  - The judge's token usage is recorded per case as `judge_input_tokens` and `judge_output_tokens`.
- R16. Each agent result row adds:
  - `provider`, `model` (the model that answered) and `judge_model` (when `--judge` is used);
  - `input_tokens` and `output_tokens`. The existing `tokens` field stays.
- R17. Agent result files are named `agent-<provider>-<model-slug>-<YYYYmmdd-HHMMSS>.jsonl` and `.md`.
  The slug is the model name with every character outside `[A-Za-z0-9.-]` replaced by `_`.
  Tools-mode file names are unchanged.
- R18. The agent-mode markdown summary starts with a header block, followed by the existing table
  and latency line:
  - provider, base URL (`openai_compat` only), model, judge provider and model (if any);
  - `Cases: <ran> of <selected> run` and, if the run stopped early, `(stopped: daily rate limit)`;
  - the number of cases that ended in an error;
  - total input, output and judge tokens;
  - estimated cost. Cost comes from a price table in `run_eval.py`, in USD per million tokens in/out:
    - `claude-haiku-5-5` costs 0.10 / 0.50.
    - `claude-opus-5-5` costs 4 / 20.
    - Every `openai_compat` model shows `$0.00 (free tier assumed)`.
    - Any other Claude model shows `n/a`.
    - Judge tokens are priced at the judge model's rate.
- R19. Errors are handled per case:
  - `DailyLimitError` from the agent or the judge stops the run cleanly. No new cases start, and
    cases already running finish or are dropped.
  - The results gathered so far are written and summarized. The script prints
    `Stopped early: daily rate limit after <n> of <m> cases` and exits 0 unless `--min-pass` fails.
  - A 401/403 from the agent or the judge (`OpenAICompatError` or Anthropic `APIStatusError`)
    also stops the run cleanly and writes partial results. The script prints
    `Stopped early: authentication failed after <n> of <m> cases` and exits non-zero.
  - Any other exception from the agent is recorded as a result row with `error: "<Type>: <msg>"`,
    `answer_correct: False` and the other metrics `None`, and the run goes on.
  - If the agent finished but the judge fails, the row keeps the answer, metrics and agent tokens
    and sets `judge_faithful: None` and `judge_error`. If scoring fails, the row keeps the answer
    and tokens, sets `scoring_error` and `answer_correct: False`, and the other metrics are `None`.
    The header adds `Judge errors: N, scoring errors: M (answers kept)` when there are any.
  - Result rows stay in case-file order.
- R20. `--per-category N` picks the first N cases of each category in file order. It is applied
  after `--category` and before `--limit`. Example: 5 per category gives 30 cases across all 6
  categories.
- R21. If `--workers` is not given, the default is 4 for `anthropic` and 1 for `openai_compat`, to
  stay under the free-tier RPM and TPM limits.
  The default is also 1 when only the judge is `openai_compat` (e.g. a Claude agent with a free judge).
- R22. Tools mode is unchanged and still passes 200/200.

Tests and docs
- R23. No test makes a network call. The OpenAI loop tests use a `FakeChat` that returns scripted
  dicts, following the `FakeMessages` pattern. Client retry tests use `httpx.MockTransport` and an
  injected `sleep` that records waits instead of sleeping.
- R24. `tests/conftest.py` sets `SB_PROVIDER=anthropic` before any `shadow_budget` import, the same
  way it pins `SB_DB_PATH`. A developer's shell env then cannot change the default-path tests.
- R25. `docs/AGENT.md` documents the free-provider setup for Groq and Gemini, the new env vars,
  `--per-category`, the daily-limit behaviour, and a note on comparability: use the same cases and
  the same judge when comparing models. The README is not changed.

## Acceptance criteria

These are the general gates and must pass after every slice:
- `ruff check shadow_budget evals tests scripts` reports no errors.
- `pytest -q` passes with no network access.
- `python evals/run_eval.py tools` prints 200 cases with `pass` at 100.0% for ALL.
- `git diff --stat` shows no change to `evals/cases.jsonl`, `README.md` or `.github/`.

Per requirement:

| Req | Check |
|---|---|
| R1 | A unit test reloads `config` under `monkeypatch.setenv` and asserts the defaults. `SB_PROVIDER=openai_compat` with no `SB_MODEL` gives `openai/gpt-oss-120b`. The judge defaults follow the provider. |
| R2 | `tests/test_agent_loop.py` is not modified and passes. `requirements-agent.txt` adds only `httpx>=0.28,<1`; in a clean 3.12 venv `pip install -r requirements-agent.txt` installs the previous set plus `httpx`, `httpcore` and `certifi` (see the deployment notes). |
| R3, R5, R6 | MockTransport tests cover four cases. A 200 response is returned as a dict. A 400 raises `OpenAICompatError` with status 400. A 500 then 200 succeeds after one retry. The exception string does not contain the key. |
| R4 | MockTransport tests cover four cases. A 429 with `Retry-After: 3` then 200 records a wait of 3 and succeeds. A 429 with "try again in 7.5s" records 7.5. A 429 whose body says "requests per day (RPD)" raises `DailyLimitError` with no wait. Seven 429s in a row raise `RateLimitError`. |
| R7, R9, R10, R11 | FakeChat tests cover these cases: a tool call then an answer, producing the same trace fields as the Claude test; the first request has a system message equal to `SYSTEM_PROMPT` and `tools == OPENAI_TOOL_SCHEMAS`; invalid-JSON arguments give an `is_error` ToolCall and the loop continues to an answer; `finish_reason="length"` ends with `[truncated]` and `max_tokens`; a response with no `usage` gives 0 tokens and does not crash; a missing tool-call id is filled in; the step limit gives `max_steps`; the assistant message that is sent back has no `reasoning` key. |
| R8 | A test asserts the 6 names match `TOOL_SCHEMAS`, each has `type == "function"`, the parameters are objects, and no schema contains `{"type": "null"}`. |
| R12 | `AgentResult(...).to_dict()` contains `provider`. The existing `test_api.py` passes. |
| R14–R18 | Tests call a refactored `run_agent_cases(...)` with a monkeypatched `agent.ask` (no network). Rows contain `provider`, `model`, `input_tokens` and `output_tokens`. `summarize` with meta prints the header lines. `estimate_cost` returns the right totals: 1M in plus 1M out on `claude-haiku-5-5` is $0.60, on `claude-opus-5-5` is $24.00, and is $0 on `openai_compat`. The file name helper gives `agent-openai_compat-openai_gpt-oss-120b-<stamp>`. |
| R15 | Tests run the openai_compat judge with FakeChat. Valid JSON is parsed. Invalid JSON gives `faithful=None`. |
| R19 | A test case: a fake `ask` raises `DailyLimitError` on the 3rd of 5 cases, with workers set to 1. Two results come back and the stop reason is `daily_limit`. A fake that raises `ValueError` on one case produces an error row and the run continues. A 401/403 from the agent or judge stops the run (`auth_failed`, non-zero exit, partial results written). A judge error keeps the answer and sets `judge_error`; a scoring error sets `scoring_error`. |
| R20, R21 | Unit tests on the case-selection helper and the worker-default helper. |
| R25 | `docs/AGENT.md` contains a "Free provider (Groq / Gemini)" section with the env vars and commands. It contains no results numbers. |

Manual check, optional and needing a real Groq key: run
`SB_PROVIDER=openai_compat SB_OPENAI_API_KEY=... python evals/run_eval.py agent --per-category 2`.
It should write `evals/results/agent-openai_compat-openai_gpt-oss-120b-*.jsonl`.

## Technical approach

Client library: plain `httpx`, not the `openai` package.
- `anthropic` and `mcp` depend on `httpx2`, not `httpx`, so `httpx` is a new runtime dependency. It adds
  three small pure-Python distributions (`httpx`, `httpcore`, `certifi`) to the image and no change to
  the default Docker behaviour. It is already in `requirements-dev.txt` for the API tests.
- The `openai` package would add the SDK plus `tqdm`, and pin another fast-moving SDK version range.
  We need one endpoint (`POST /chat/completions`).
- The 429 behaviour we need is custom: honour `Retry-After`, detect daily quotas, and stop instead of
  retrying. The SDK's built-in retries would need to be turned off and wrapped anyway. With httpx the
  429 handling is explicit and testable with `httpx.MockTransport`.
- The cost is about 100 lines of client code and dict-based responses rather than typed objects.
  That is acceptable at this size.
- `httpx` is added explicitly to `requirements-agent.txt` (`httpx>=0.28,<1`) because the code now
  imports it directly.

Code must stay compatible with Python 3.12: CI and the Docker image use 3.12, and ruff targets py312.
The local venv is 3.14.

Files

| File | Change |
|---|---|
| `shadow_budget/config.py` | `AGENT_PROVIDER`, provider-aware `AGENT_MODEL` default, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MAX_TOKENS`, `OPENAI_REASONING_EFFORT`, `JUDGE_PROVIDER`, provider-aware `JUDGE_MODEL`. |
| `shadow_budget/openai_compat.py` (new) | `OpenAICompatClient`, `OpenAICompatError`, `RateLimitError`, `DailyLimitError`, retry and wait parsing. |
| `shadow_budget/agent.py` | `provider` argument, `make_client`, `OPENAI_TOOL_SCHEMAS` (`to_openai_tools`), `_ask_openai_compat`, `AgentResult.provider`. The Claude loop is moved into `_ask_anthropic` with no other changes. |
| `evals/run_eval.py` | Provider-aware clients and judge, `run_agent_cases` (submit/collect with a stop `threading.Event`), `select_cases` (`--per-category`), `estimate_cost`, `PRICES_PER_MTOK`, `result_stem`, summary header, worker default. |
| `requirements-agent.txt` | Add `httpx>=0.28,<1`. |
| `tests/conftest.py` | Pin `SB_PROVIDER=anthropic`. |
| `tests/test_openai_compat.py` (new) | Client tests (MockTransport) and OpenAI-loop tests (FakeChat). |
| `tests/test_eval_provider.py` (new) | Eval selection, cost, early stop, error rows, summary header, file naming. |
| `docs/AGENT.md` | Free-provider section and env var list. |

Data model: `AgentResult` gains `provider`. The JSONL rows gain `provider`, `model`, `judge_model`,
`input_tokens`, `output_tokens`, `judge_input_tokens`, `judge_output_tokens`, and `error` when a case
fails. There is no database change.

External services
- Groq: base URL `https://api.groq.com/openai/v1`, model `openai/gpt-oss-120b`. Groq's published
  free-tier limits for this model are about 30 RPM, 1K RPD, 8K TPM and 200K TPD. They change, so
  check the console. TPM and TPD are the binding limits: each case makes several requests carrying
  tool schemas and tool outputs, so expect roughly tens of cases per day, not 200.
- Gemini: base URL `https://generativelanguage.googleapis.com/v1beta/openai/`. The model name is a
  TODO the developer picks, e.g. a current Flash model. The client must join paths so that a
  trailing slash on the base URL is not doubled.
- API keys: `SB_OPENAI_API_KEY`, which is TODO and supplied by the developer. Never commit it.

## Slices

### Slice 1: Provider config, httpx client and OpenAI-compatible agent loop ✅
Files: `shadow_budget/config.py`, `shadow_budget/openai_compat.py` (new), `shadow_budget/agent.py`,
`requirements-agent.txt`, `tests/conftest.py`, `tests/test_openai_compat.py` (new).
Covers R1–R13, R23, R24.

Acceptance:
- The general gates pass: ruff, `pytest -q`, and tools eval at 200/200.
- `tests/test_agent_loop.py` is unchanged and passes.
- The new tests cover every R3–R12 row in the acceptance table, with no network.
  `pytest -q tests/test_openai_compat.py` passes with networking disabled; a socket-blocking
  fixture is optional.
- `python -c "from shadow_budget import agent; print(len(agent.OPENAI_TOOL_SCHEMAS))"` prints `6`.
- `SB_PROVIDER=openai_compat python -m shadow_budget.agent "x"` with no key exits with a clear
  message that `SB_OPENAI_API_KEY` is not set, and no traceback from httpx.

### Slice 2: Provider-aware eval (judge, metadata, tokens/cost, daily-limit stop, subsets) ✅
Files: `evals/run_eval.py`, `tests/test_eval_provider.py` (new).
Covers R14–R22.

Acceptance:
- The general gates pass. `python evals/run_eval.py tools` is still 200/200 and still writes `tools-<stamp>.*`.
- The new tests cover the R14–R21 rows, with no network.
- `python evals/run_eval.py agent --help` lists `--per-category`, and the `--workers` default is
  described as provider-dependent.
- `SB_PROVIDER=openai_compat python evals/run_eval.py agent --per-category 1` with no key fails
  quickly with the missing-key message. No results file is written and no traceback appears.

### Slice 3: Documentation ✅
Files: `docs/AGENT.md`.
Covers R25.

Acceptance:
- The general gates pass.
- `docs/AGENT.md` has a "Free provider (Groq / Gemini)" section that covers:
  - export commands for Groq (`SB_PROVIDER`, `SB_OPENAI_API_KEY`, optional `SB_MODEL` and `SB_OPENAI_BASE_URL`);
  - the Gemini base URL variant;
  - `python evals/run_eval.py agent --per-category 5`;
  - the daily-limit behaviour and the `--workers 1` default;
  - the results file naming;
  - the comparability guidance: same case selection and same judge for both models, and Claude
    runs reserved for the final numbers.
- The env var list in the Deploy section mentions the new variables and states that the default
  stays Anthropic.
- `README.md` and `evals/cases.jsonl` are unchanged.

### Slice 4: Scorer robustness and `rescore` mode ✅
Files: `evals/run_eval.py`, `tests/test_eval_rescore.py` (new), this spec.

Problem: a real Groq run (`agent-openai_compat-openai_gpt-oss-120b-20261214-190914`) showed the
deterministic scorer penalising formatting, not facts. Answers used Unicode hyphens
(`SB‑2017‑000527` with U+2011), CJK brackets (`【ref: …】`) and narrow no-break spaces, so exact
ref/citation checks failed. `numbers_in` also read contract reference numbers as numbers
(`SB-2016-002471` → -2016, -2471), which dragged `numeric_faithfulness` down on correct answers.

Requirements
- R26. `normalize_answer()` is applied to the answer before every deterministic check (correctness,
  citations, refs, numbers), and to the tool-output blob where refs and entities are compared:
  NFKC, Unicode hyphens and minus (U+2010–U+2015, U+2212, small/fullwidth hyphen-minus) → `-`,
  fullwidth/CJK brackets (`【】［］〔〕〖〗`) → `[]`, NBSP/thin/narrow and other Unicode spaces → ` `,
  zero-width characters removed, curly quotes → straight quotes. The same scorer runs for every provider.
- R27. `numbers_in` ignores contract reference numbers (`[ref: …]` spans and `SB-YYYY-NNNNNN`) and ISO
  or written dates, and treats `-` as a minus sign only when it is not preceded by a letter or digit
  (so `2017-2018` is two years, not -2018). Year skipping and the `abs(n) >= 100` faithfulness rule
  stay. Amounts such as `$142.8 k` and `$4.32 K` parse as thousands.
- R28. No genuine check is loosened: a wrong ref, a wrong amount and a missing citation still fail.
- R29. `python evals/run_eval.py rescore <results.jsonl> [--db …] [--cases …]` re-scores saved answers
  with no LLM call. It re-runs each row's recorded tool calls (`name({json args})`) against the local
  DuckDB to rebuild the outputs, recomputes `retrieval_hit`, `answer_correct`, `citation_ok` and
  `numeric_faithfulness`, and keeps every other field (provider, model, tokens, judge results, error
  rows) unchanged. It writes `<stem>-rescored.jsonl` and `.md` next to the input, with the same
  summary header (taken from the original `.md` when present) and table.
- R30. Tools mode is unchanged (200/200) and existing tests keep passing.
- R31. `numeric_faithfulness` also accepts numbers that appear inside string values of the tool
  outputs (e.g. the `$100k` in the flag name "Single bid over $100k"), parsed with the same
  `numbers_in` and normalization, so reference numbers and dates in strings are still skipped.
  The tools-mode check (`numbers_in_json`) is unchanged.
- R32. It stays strict: a number that appears nowhere in the tool outputs (neither as a JSON number
  nor inside a string) is still unsupported, and numbers the model derived itself (e.g. "101 %")
  are not accepted. The real search-002 "$83.1 M" error is still flagged.
- Note: ref and citation checks stay plain substring matches. Reference numbers are fixed-width
  (`SB-YYYY-NNNNNN`), so one ref cannot be a prefix of another.

Acceptance:
- The general gates pass.
- Tests in `tests/test_eval_rescore.py` use real answer strings from the Groq run for each fix
  (Unicode hyphens in citations and refs, CJK brackets, reference numbers not counted as numbers,
  `k`/`K` amounts with Unicode spaces, dates ignored) and for each negative case (wrong ref, wrong
  amount, missing citation).
- A rescore test runs on a small results file with no network and checks the `-rescored` output and
  that non-metric fields are unchanged.
- `python evals/run_eval.py rescore evals/results/agent-openai_compat-openai_gpt-oss-120b-20261214-190914.jsonl`
  writes the `-rescored` files; anomaly_explain-003, search-002 and search-003 score as correct.
- Tests cover R31 (a flag threshold such as `$100k` quoted from a flag name counts as supported) and
  R32 (a number absent from every tool output, a derived percentage, and the search-002 `$83.1 M`
  error stay unsupported).

## Deployment notes

- Environments: local dev only. Nothing is deployed by this work, and deploy-worker has nothing to push.
- Docker: the image gains `httpx`, `httpcore` and `certifi` (decision: keep plain `httpx` as an
  explicit dependency; `anthropic` and `mcp` depend on `httpx2`, not `httpx`).
  The image's default behaviour (Anthropic, `ANTHROPIC_API_KEY`) is unchanged. The Docker smoke test
  in `ci.yml` does not call an LLM and needs no change.
- CI:
  - `ci.yml` needs no new secrets. All new tests are offline.
  - `agent-eval.yml` keeps using Anthropic by default. Its uploaded results will now be named
    `agent-anthropic-claude-opus-5-5-*`, which is a cosmetic change.
- Env vars added, all optional, with Anthropic as the default: `SB_PROVIDER`, `SB_OPENAI_BASE_URL`,
  `SB_OPENAI_API_KEY` (TODO, supplied by the developer), `SB_OPENAI_MAX_TOKENS`,
  `SB_OPENAI_REASONING_EFFORT`, `SB_JUDGE_PROVIDER`. `SB_MODEL` and `SB_JUDGE_MODEL` get
  provider-aware defaults.
- Python: the code must run on 3.12 (CI and Docker) and 3.14 (the local venv).

## Open questions (with recommended defaults)

1. Should the web app (`/api/ask`, `/healthz llm_enabled`) also support `openai_compat`?
   Default: no. It stays Anthropic-only, because the deploy is not the target here.
   A follow-up would make `llm_enabled` and the 503 check look at the active provider's key and map
   `OpenAICompatError` to 429/502.
2. Which judge should the README comparison use? Default: the same judge for both models, preferably
   Claude, so `judge_faithful` measures the answers and not the judge.
   `numeric_faithfulness` is deterministic and free, and should be the headline faithfulness metric
   for free dev runs.
3. Should a run stopped by a daily limit exit non-zero? Default: exit 0 with a clear
   `Stopped early` line and a partial header, since partial runs are expected on free tiers.
   `--min-pass` still applies to the cases that ran.
   (Authentication failures, by contrast, exit non-zero: see R19.)
4. What should `SB_OPENAI_MAX_TOKENS` default to? Default: 4096, not Claude's 16000, because Groq
   counts requested tokens against the 8K TPM limit. Truncation shows up as `stop_reason=max_tokens`,
   so it is visible in results. Raise it if truncations appear.
5. Should `reasoning_effort` be sent? Default: not sent, which keeps the provider default.
   The developer can set `SB_OPENAI_REASONING_EFFORT=medium` to roughly match `SB_EFFORT=medium`.
   The value used should be recorded in the run header; this is included in R18's header block if
   it is set.
6. Should there be provider-specific key fallbacks (e.g. `GROQ_API_KEY`, `GEMINI_API_KEY`)?
   Default: no, only `SB_OPENAI_API_KEY`, to keep one obvious variable.
7. How should runs be resumed across days? Default: out of scope. `--per-category N` gives a
   stratified subset (e.g. 5 per category = 30 cases) that fits a free daily quota and can be
   repeated on Claude for a like-for-like comparison. A `--skip-ids-from <results.jsonl>` resume
   option could follow.
8. Should Anthropic eval runs also get per-case error capture (R19)? Default: yes. It only affects
   the eval script, not the agent, and stops one transient error from discarding a full paid run.
9. Large tool outputs and Groq's 8K TPM: a single request over the limit returns 413, which is
   recorded as an error row. Default: do not truncate tool outputs, so the trace stays identical to
   the Claude path. Revisit if many 413s appear.
10. Should the `$0.00` cost for `openai_compat` be configurable for paid tiers? Default: no. The
    label says "free tier assumed".
