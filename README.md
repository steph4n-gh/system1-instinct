<p align="center">
  <img src="assets/system1-logo.jpg" alt="System 1: Instinct logo" width="128" />
</p>

# System 1: Instinct

**Stop paying an LLM API call to make the same repeatable decision thousands of times a day.**

**System 1: Instinct** is a decision runtime for Python. Put it in front of an LLM, a local model, or a tool router. You describe a decision as a typed schema and teach it a few examples per option. It then answers the inputs it recognizes on CPU and hands everything else back to your model (`is_ambiguous=True`).

- **It is not an LLM.** It ships no pretrained weights and needs only NumPy and `cryptography`.
- **It abstains instead of guessing.** With zero examples it escalates every request. After teaching, a conformal gate still rejects ambiguous and out-of-scope inputs.
- **It is small and fast.** The skill taught below saves to a `.s1m` file of about 41 KiB. One decision takes about 0.2 ms on Apple Silicon and about 3 ms on a shared cloud VM.

[![CI](https://github.com/steph4n-gh/system1-instinct/actions/workflows/ci.yml/badge.svg)](https://github.com/steph4n-gh/system1-instinct/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)

[Quickstart](#quickstart) · [Teaching](#teach-it-from-what-you-already-have) · [Results](#results-on-public-data) · [When to use it](#choose-between-instinct-an-encoder-and-an-llm) · [Drop-in replacements](#drop-instinct-into-existing-projects) · [Honest limits](#honest-limits) · [Documentation](docs/README.md)

---

## Quickstart

```bash
python -m pip install system1-instinct
```

Define a schema with `ChoiceField`, `BooleanField`, `MultiChoiceField`, or `ScoreField`, teach it, and decide:

```python
from system1 import BooleanField, BoundedReviewFallback, ChoiceField, DecisionSchema, SystemOneEngine

class SupportTriage(DecisionSchema):
    queue = ChoiceField(
        options=["refunds", "account_access", "technical_bug"],
        descriptions={
            "refunds": "Chargebacks, duplicate billing, invoice disputes, cancel and refund",
            "account_access": "Password reset, locked out, 2FA code not arriving, SSO login failure",
            "technical_bug": "502 bad gateway, crash on startup, API timeout, webhook failing",
        },
    )
    urgent = BooleanField(description="True if production is down, security is compromised, or money is blocked")

# 1. BEFORE (0 examples): strict mode abstains instead of guessing
engine = SystemOneEngine(SupportTriage, strict_mode=True, use_cache=False)
unseen_ticket = "Production webhook endpoint returning 502 bad gateway and API timeout"
before = engine.decide(unseen_ticket, strict=True, record_receipt=False)
print(before.is_ambiguous)  # -> True (escalate to your fallback or LLM)

# 2. TEACH: from application outcomes, labels, or a teacher callable
engine.learn_from_outcome(
    "Charged twice on my Visa invoice, please refund the duplicate billing charge",
    outcome={"queue": "refunds", "urgent": False},
)
engine.learn_from_outcome(
    "Locked out of SSO login because my 2FA reset code is not arriving",
    outcome={"queue": "account_access", "urgent": True},
)
engine.learn(
    "API timeout and 502 bad gateway crashing production startup after deploy",
    {"queue": "technical_bug", "urgent": True},
)

# Or wrap any LLM callable so uncertain queries teach Instinct automatically:
fallback = BoundedReviewFallback(
    engine,
    review_fn=lambda prompt: {"queue": "technical_bug", "urgent": True},
    auto_online_update=True,
)
fallback.decide("Webhook delivery failing with 502 bad gateway timeout in production")

# 3. AFTER: unseen phrasing resolves locally, and out-of-scope input abstains
after = engine.decide(unseen_ticket, strict=True, record_receipt=False)
print(after.is_ambiguous, after.values)
# -> False {'queue': 'technical_bug', 'urgent': True} (0 LLM calls)

oos = engine.decide("What is the best recipe for sourdough bread?", strict=True, record_receipt=False)
print(oos.is_ambiguous, oos.conformal_sets)
# -> True {'queue': [], 'urgent': []} (safe out-of-scope abstention)

# 4. Save and reload the skill (about 41 KiB)
engine.save("triage.s1m")
reloaded = SystemOneEngine.load("triage.s1m")
```

To run the demos from a source checkout:

```bash
git clone https://github.com/steph4n-gh/system1-instinct.git
cd system1-instinct
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,langchain]'

# Zero-shot, online learning, then local .s1m cutover:
python examples/drop_in/llm_cutover_dropin.py

# Break-and-teach comparison against a pretrained encoder (add --interactive for a REPL):
python examples/showcase_break_and_teach.py
```

---

## Teach it from what you already have

| Teaching path | API entrypoint | Best for |
| :--- | :--- | :--- |
| **Application outcomes** | `engine.learn_from_outcome(prompt, outcome=...)`<br>`engine.learn(prompt, labels)` | Ground truth your application already observes: UI clicks, user edits, tool exit codes, ticket resolutions. No LLM call is involved. |
| **A teacher callable** | `BoundedReviewFallback(engine, review_fn=..., auto_online_update=True, auto_compile=True)`<br>`TypeSafeClient(..., auto_cutover_lifecycle=True)` | Wrapping the model you call today, so uncertain requests go to it and its answers teach Instinct. The callable can be an OpenAI, Anthropic, or local model client. |
| **Historical logs** | `SystemOneCompiler(Schema).compile(exemplars)`<br>`engine.adapt_zero_shot(unlabeled_prompts)` | Compiling logged decisions into a versioned `.s1m` file offline, or adapting to domain jargon without labels. |

Plan on `3 to 10` examples per option to start. Accuracy plateaus around `50 to 100` examples per option.

---

## Results on public data

Every number in this section comes from a script in this repository that runs offline on public data. None of them uses a live LLM as the teacher. The replays learn from labels already on the records, and the HWU64 study uses a simulated noisy teacher. Live-LLM-teacher evaluation is planned.

### Chronological replays

Each replay starts cold, learns online from the oldest records, compiles a `.s1m` skill, and is scored on the newest records it has not seen.

| Replay | Held-out set | Answered locally | Correct when answered locally | Out-of-scope inputs rejected |
| :--- | :---: | :---: | :---: | :---: |
| [GitHub issue triage](examples/dogfood/live_github_triage.py) (`astral-sh/uv`, taught from maintainer labels) | 60 issues | 93.3% (56 of 60) | 100.0% | 96.0% (24 of 25) |
| [FDA recall triage](examples/dogfood/live_fda_recall_triage.py) (3 fields, taught from record fields) | 72 recalls | 66.7% (48 of 72) | 95.8% on all 3 fields | 100.0% (25 of 25) |

Everything not answered locally is escalated, so it costs an LLM call and is not a wrong answer.

### Noisy teacher on fresh traffic

On `64`-class `HWU64` with a simulated `10%`-noisy teacher (`7,031` qualification items and `1,076` test requests, 5 seeds):

- At a `5%` local error budget, `instinct_lexical` answers `27.68%` of requests locally at `1.68%` local error. A classical logistic classifier answers `20.46%` at `1.73%`. `instinct_hybrid` reaches `1.37%` local error.
- At a strict `1%` budget, neither Instinct nor the logistic classifier can certify the bound, so both answer `0.0%` locally.

The protocol and raw results are in [`benchmarks/heldout_traffic/REPORT.md`](benchmarks/heldout_traffic/REPORT.md).

### Against pretrained encoders

To reproduce this table, run `python benchmarks/quality/evaluate_drop_in_replacements.py`.

| Router architecture | Artifact size | `BANKING77` (32 classes clean) | `BANKING77` (32 classes typo stress) | `CLINC150-OOS` false accept (`120` OOS) | Negation and polarity accuracy | P50 CPU latency | Online rank-1 update |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical linear baseline** (`Unigram TF-IDF`) | **`85 KiB`** (no neural weights) | 77.3% | 66.0% | 3.3% | 70.0% | **`0.18 ms`** | No |
| **`all-MiniLM-L6-v2`** (`22M` dense bi-encoder) | `91.1 MB` ONNX | 91.0% | 70.7% | 8.0% | 60.0% | `1.32 ms` | No |
| **`BAAI/bge-small-en-v1.5`** (`33M` dense bi-encoder) | `67.2 MB` ONNX | **94.5%** | **77.0%** | 5.0% calibrated (100% at `0.5`) | 90.0% | `2.96 ms` | No |
| **System 1: Instinct (Static `.s1m`)** | `120 KiB` (no pretrained weights) | 87.9% | 74.2% | **0.0%** (`0 of 120`) | 90.0% | `0.22 ms` | **Yes** |
| **System 1: Instinct (`+ Online correction`)** | `120 KiB` (no pretrained weights) | 91.4% | 74.2% | **0.0%** (`0 of 120`) | **100.0%** | `0.22 ms` | **Yes** |

Bold marks the best value in each column. The latency column was recorded on one host and is comparable only within the table. `bge-small` is more accurate on clean and typo-stressed `BANKING77`. Instinct is about 560 times smaller than `bge-small`, falsely accepts none of the 120 out-of-scope queries, and can be corrected online.

Shot-by-shot adaptation curves and the six-category benchmark are in [`benchmarks/quality/README.md`](benchmarks/quality/README.md).

---

## Choose between Instinct, an encoder, and an LLM

| Your situation | Best tool | Why |
| :--- | :--- | :--- |
| You have `3 to 30` examples per option, or a model to learn from, and want to stop paying for repeatable routing, triage, tool selection, or guardrails. | **System 1: Instinct** | Answers repeat traffic on CPU, rejects out-of-scope inputs, tolerates typos, and learns online. |
| You have a handful of static examples, nothing to learn from, and users write open-vocabulary synonyms (`automobile` when your examples said `car`). | **Pretrained bi-encoder** (`bge-small` or `all-MiniLM`, `70 to 90 MB`) | Pretraining maps synonyms on day zero. It cannot be corrected online, and it falsely accepts out-of-scope queries unless you add a gate. |
| The decision needs multi-hop logic, reading comprehension across paragraphs, arithmetic, or tens of thousands of labeled examples. | **Local small LLM or a fine-tuned model** | Instinct is a linear model over text features. It cannot reason through a contract or do multi-step deduction. |
| You already run a local LLM. | **Instinct in front of it** | `BoundedReviewFallback` answers clear repeat traffic locally and wakes the LLM only on `is_ambiguous=True`. |

---

## Drop Instinct into existing projects

Each drop-in has a guide in [`docs/drop_in/`](docs/drop_in/README.md) and a runnable script in [`examples/drop_in/`](examples/drop_in/).

- **[`Instructor` in a `FastAPI` endpoint](docs/drop_in/03_instructor_structured_outputs.md).** Returns a four-field Pydantic model, escalates uncertain requests to the teacher, and cuts over to local `.s1m` execution once taught.
- **[`aurelio-labs/semantic-router`](docs/drop_in/01_semantic_router.md).** Pass your existing `Route(name=..., utterances=...)` objects to `InstinctRouteLayer(routes)`.
- **[`RouteLLM` cascades in `langchain-core`](docs/drop_in/02_routellm_cascade.md).** Plug a `RunnableLambda` into an LCEL pipeline to route queries on CPU.
- **[`Llama-Prompt-Guard`](docs/drop_in/04_prompt_guard_security.md).** Pre-screens prompts with negation-scope handling, so benign prompts that contain words like `ignore` or `system` are not blocked.
- **[A `poke-env` agent on Pokémon Showdown](docs/drop_in/06_poke_env_showdown_agent.md).** A `Player` subclass that adapts turn by turn and compiles to a small `.s1m` policy.

The teachers in these example scripts are stubs or dataset labels, not live models.

The package also includes MCP proxies (in-process, stdio, and Streamable HTTP), FastAPI, ASGI, and gRPC adapters, Ed25519-signed decision receipts with a SQLite ledger, automatic teacher-to-local cutover with drift monitoring, per-decision explanations, and a multi-tenant skill fleet. See [Application integrations](docs/integrations.md) and the [changelog](CHANGELOG.md).

---

## Evaluate a skill before you promote it

Run `system1 eval` on held-out rows before you ship a `.s1m` file or change the abstention target `alpha`. It reports overall accuracy, accuracy on accepted decisions, local coverage, and how much traffic was deferred as ambiguous or unfamiliar. `--recalibrate` refits temperature scaling and conformal quantiles on fresh rows without retraining the decision weights.

```bash
system1 eval fda_triage.s1m heldout.jsonl --recalibrate calib.jsonl -o fda_triage_recal.s1m --alpha 0.10
```

```python
import system1

report = system1.evaluate("fda_triage_recal.s1m", "heldout.jsonl", alpha=0.10)
print(report.summary_table())
```

A sample report is in [Measured limits and evidence](docs/limits.md#sample-evaluation-report).

---

## Honest limits

- **No published result uses a live LLM teacher.** The runtime can wrap one, and that path has not been evaluated. Replays learn from record labels, example scripts use stubs, and the HWU64 study simulates teacher noise.
- **Latency depends on the host and the skill.** The Quickstart skill measured `0.214 ms` median per decision on Apple Silicon and `3.1 ms` on a shared 4-vCPU cloud VM. Compiled replay skills measured `0.23 to 0.64 ms`.
- **It is a linear model over hashed text features.** It does not know synonyms it has not been taught, and it does not reason.
- **Online lessons are bounded.** On fields with more than 8 options, each option keeps its newest 64 online lessons.
- **The fast paths do not cover every skill.** `compile_callable()` raises for skills with exemplar banks or hierarchical heads, among other cases. `decide_batch` runs one prompt at a time on online-taught skills.
- **One engine decides one prompt at a time.** More threads do not add throughput. Use one engine per process to use more cores.

Hardware, scripts, file sizes, and every measurement behind these statements are in [Measured limits and evidence](docs/limits.md).

---

## Read the documentation

| Goal | Guide |
| :--- | :--- |
| **Drop Instinct into `Semantic Router`, `RouteLLM`, `Instructor`, `Prompt-Guard`, or `poke-env`** | [Drop-in replacement guides (`docs/drop_in/README.md`)](docs/drop_in/README.md) |
| **Wrap an OpenAI, Anthropic, or Gemini client and cut over** | [LLM auto-cutover guide (`docs/drop_in/05_llm_observe_and_cutover.md`)](docs/drop_in/05_llm_observe_and_cutover.md) · [`TypeSafeClient` reference (`docs/typesafe.md`)](docs/typesafe.md) |
| **Teach, qualify, and version skills with `TeachingSession`** | [Correct, compare, and adopt a skill](docs/guides/correcting_skills.md) · [Teach and compile a decision skill](docs/guides/training_experts.md) |
| **Connect skills to LangChain, MCP, FastAPI, ASGI, or gRPC** | [Application integrations](docs/integrations.md) · [Add an explicit tool policy](docs/guides/policy_guard.md) |
| **Check what was measured, where, and how** | [Measured limits and evidence](docs/limits.md) |
| **Inspect the math and architecture specifications** | [Technical specification](docs/architecture/technical_specification.md) · [Whitepaper](docs/paper/system1_whitepaper.md) · [Conformal gating notes](docs/paper/conformal_gating.md) |

**Version 1.3.1:** [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache License 2.0](LICENSE)
