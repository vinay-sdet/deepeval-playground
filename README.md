# DeepEval Playground

A hands-on playground for learning [DeepEval](https://deepeval.com/docs) —
the framework for testing and evaluating LLM outputs with Pytest-style tests.

Instead of building a production application, this project explores DeepEval
through four progressively more realistic evaluation scenarios, ranging from a
deterministic string comparison to judging the spoken reply of a voice agent.

- Python 3.12 (pinned in `.python-version`)
- DeepEval 4.3.7 (pinned in `pyproject.toml` / `uv.lock`)
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for environment and dependency management

## Project structure

```text
.
├── first_deepeval.py            # 001 — Exact match on a local greeting function
├── Groq_Qwen_vs_Groq_openIA.py  # 002 — Groq Qwen model scored by a DeepEval judge
├── real_word_scenario.py        # 003 — Live BrowserBash chatbot scored by a judge
├── voice_agent.py               # 004 — Speech-to-speech agent scored from its transcript
├── pyproject.toml               # Project metadata and the pinned deepeval dependency
├── uv.lock                      # Locked dependency versions
├── .python-version              # Python 3.12
├── .env.example                 # Template for API keys / judge-model settings (copy to .env)
├── install.md                   # Original chapter setup notes (see note below)
└── Notes.md                     # Scratch notes (currently empty)
```

> **Note:** `install.md` refers to an earlier layout (`test_hello_world.py`
> inside a `chapter_19_DeepEval_Basics/` folder). The test in the current
> layout is `first_deepeval.py` at the repository root — use the file names
> in this README.

## The four scenarios

Each file is a self-contained test: it produces an output from some *system
under test*, wraps it in a DeepEval `LLMTestCase`, and asserts metrics on it.

| # | File | System under test | Metrics | API key needed? |
|---|------|-------------------|---------|-----------------|
| 001 | `first_deepeval.py` | Local `greet(name)` function | `ExactMatchMetric` | No |
| 002 | `Groq_Qwen_vs_Groq_openIA.py` | `qwen/qwen3.8-27b` on Groq (`llm_response`) | `AnswerRelevancyMetric` (≥ 0.8), `HallucinationMetric` (≥ 0.3) | Groq |
| 003 | `real_word_scenario.py` | Live BrowserBash chatbot over HTTP (`llm_response_via_chatbot`) | `AnswerRelevancyMetric` (≥ 0.8), `HallucinationMetric` (≥ 0.3) | Judge only* |
| 004 | `voice_agent.py` | macOS `say` TTS → Groq Whisper ASR → dummy rule-based agent → TTS → ASR | `AnswerRelevancyMetric` (≥ 0.8), `HallucinationMetric` (≥ 1.0) | Groq |

\* Scenario 003 calls a public chatbot endpoint directly; the keys are only
needed for DeepEval's judge model (see “Model under test vs. judge model”).

### 001 — `first_deepeval.py` (Exact Match, no LLM involved)

The starter test. `greet("World")` must return exactly `"Hello, World!"` —
every character, including punctuation, is checked by `ExactMatchMetric`.
This test is deterministic and runs offline with no API key.

### 002 — `Groq_Qwen_vs_Groq_openIA.py` (LLM under test + LLM judge)

Asks Qwen on Groq “What is 2+2? Reply with just the number.”, then scores the
answer with LLM-as-a-judge metrics against the context `2+2=4`. This is where
the distinction between the *model under test* and the *judge model* appears.

### 003 — `real_word_scenario.py` (Judging a live external system)

Posts a question to a live BrowserBash chatbot (`CHAT_URL` in the file) with a
fresh `visitorId` per run, then judges the reply against the documented fact
that the global CLI install command is `npm install -g browserbash-cli`.
There is no `expected_output` — correctness comes entirely from the `context`
given to the hallucination metric.

### 004 — `voice_agent.py` (End-to-end voice evaluation)

The most complete scenario:

1. The caller's question is synthesised to audio with macOS `say`.
2. Groq Whisper (`whisper-large-v3-turbo`) transcribes it.
3. A dummy, keyword-based help-desk agent replies (opening hours 9 AM–5 PM).
4. Each reply sentence is spoken, transcribed back, and stitched into one
   transcript (also saved as `reply.wav` / `reply.txt` in the pytest
   `tmp_path`).
5. DeepEval judges that *heard* transcript — not the intended caption — for
   relevancy to the question and consistency with the ground-truth context.

The test is automatically skipped on systems without macOS speech synthesis
(`shutil.which("say") is None`), including Windows and Linux.

## Core concept: model under test vs. judge model

Every scenario follows the same pattern:

```python
from deepeval import assert_test
from deepeval.metrics import ExactMatchMetric  # or LLM-judge metrics
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input=...,            # question/prompt given to the system under test
    actual_output=...,    # what the system actually returned
    expected_output=...,  # optional: exact expected answer
    context=[...],        # optional: ground-truth facts for judge metrics
)
assert_test(test_case, [ExactMatchMetric()])
```

- **Model under test** — whatever produces `actual_output`: a plain Python
  function, Qwen on Groq, the BrowserBash bot, or the voice agent.
- **Judge model** — a separate LLM that DeepEval calls to run LLM-as-a-judge
  metrics (`AnswerRelevancyMetric`, `HallucinationMetric`). It is configured
  once (below) and is *not* the same model being tested in scenario 002.
- **Thresholds** — each metric must meet its threshold or `assert_test` fails
  the test. Note the hallucination bar differs between scenarios: `0.3` in
  scenarios 002–003 vs. a strict `1.0` in `voice_agent.py`.

## Setup

### 1. Install dependencies

```sh
uv sync --locked
```

This creates `.venv` and installs DeepEval 4.3.7 at the exact versions in
`uv.lock`. Check `uv --version` first if `uv` is not installed.

### 2. Configure environment variables

```sh
cp .env.example .env
```

Fill in `.env` as needed (see `.env.example` comments):

- `GROQ_API_KEY` — required for scenarios 002 and 004, and for the judge model.
- `OPENAI_API_KEY` — only if you use an OpenAI model as the DeepEval judge
  instead of the Groq judge configured below.
- `LOCAL_MODEL_API_KEY=${GROQ_API_KEY}` — points DeepEval's judge at Groq.

### 3. Configure the judge model (scenarios 002–004)

Run this once from the repository root:

```sh
uv run deepeval set-local-model --model openai/gpt-oss-120b --base-url https://api.groq.com/openai/v1 --save=dotenv:.env
```

This registers Groq's `gpt-oss-120b` as DeepEval's judge for the
relevancy/hallucination metrics. Alternatively, uncomment the
`LOCAL_MODEL_*` settings in `.env` to judge with any local
OpenAI-compatible server (e.g. Ollama/vLLM on `http://localhost:8000/v1`).

## Running the tests

Files are not named `test_*.py`, so run each one explicitly through the
DeepEval CLI (plain `pytest` discovery will not pick them up):

```sh
# 001 — offline, deterministic, no keys needed
uv run deepeval test run first_deepeval.py

# 002 — Qwen on Groq, judged answer-relevancy + hallucination
uv run deepeval test run Groq_Qwen_vs_Groq_openIA.py

# 003 — live BrowserBash chatbot, judged against documented context
uv run deepeval test run real_word_scenario.py

# 004 — voice agent (macOS only; auto-skipped elsewhere)
uv run deepeval test run voice_agent.py
```

Look for `1 passed` and a passing score summary from DeepEval for each file.

You can also recreate a fresh setup from scratch with:

```sh
uv init --bare --no-workspace --python 3.12
uv python pin 3.12
uv venv --python 3.12
uv add "deepeval==4.3.7"
```

## Troubleshooting

- **`voice_agent.py` is skipped** — expected on Windows/Linux; it needs the
  macOS `say` command. On a Mac, ensure `say -v Samantha` works.
- **Authentication / missing-key errors in 002–004** — copy `.env.example` to
  `.env`, set `GROQ_API_KEY`, and run the judge-model command above. Never
  commit `.env`.
- **Empty transcript / empty chatbot reply** — the tests raise `ValueError`
  if audio transcription or the BrowserBash endpoint returns nothing; check
  your connection and Groq quota.
- **Tests look flaky** — scenarios 002–004 call live APIs (Groq, the chatbot
  endpoint) through a non-deterministic judge, so scores can vary between
  runs. Scenario 001 is fully deterministic.

## Known limitations

- `openai`, `python-dotenv`, and `pytest` are imported by the tests but not
  declared directly in `pyproject.toml`; they currently arrive as transitive
  DeepEval dependencies pinned by `uv.lock`.
- The BrowserBash endpoint and bot ID are hard-coded in
  `real_word_scenario.py`, and the voice agent in scenario 004 is a
  keyword-matching dummy — both are fixtures for evaluation practice, not
  production components.
- `Groq_Qwen_vs_Groq_openIA.py` contains a leftover empty stub
  (`llm_response_via_chatbot`) and commented-out judge experiments.

## Further reading

- [DeepEval documentation](https://deepeval.com/docs)
- [Exact Match metric](https://deepeval.com/docs/metrics-exact-match)
- [Hallucination metric](https://deepeval.com/docs/metrics-hallucination)
- [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)
