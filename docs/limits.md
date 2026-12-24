# Measured limits and evidence

This page records what the package does and does not do, and where each number in the [README](../README.md) comes from. Every measurement names its host. Latency does not transfer between hosts, so measure on your own hardware before you rely on a figure.

## What the code and the measurement passes show

| Topic | Finding |
| :--- | :--- |
| **Weights** | No pretrained weights. The default projector is `DeterministicSemanticProjector` (hashed lexical features). `HybridProjector` (`UnifiedHybridProjector`) is an optional TF-IDF, truncated-SVD, and character n-gram representation, also with no pretrained weights. `LocalNeuralProjector` is exported from `system1`, initialized with `numpy.random.RandomState(seed)`, and unused unless you pass `projector=`. |
| **Teachers** | No published result uses a live LLM teacher. The uv replay copies maintainer labels. The FDA replay copies `regulatory_center`, `hazard_class`, and the Class I flag off each record. [`examples/drop_in/llm_cutover_dropin.py`](../examples/drop_in/llm_cutover_dropin.py) uses a keyword stub. The HWU64 study uses a simulated 10% noisy teacher ([`benchmarks/heldout_traffic/README.md`](../benchmarks/heldout_traffic/README.md)). [`benchmarks/prequential/README.md`](../benchmarks/prequential/README.md) adds a `system1.cassette.v1` socket-blocked causal replay fixture (`59.3%` in-scope coverage at `0.0%` conditional error and `53.1%` teacher call reduction on the 32-step evaluation tail). The runtime can wrap a live client; that path is not a published evaluation. |
| **Model capacity** | Decision heads are linear and spectral maps over text features. Accuracy plateaus around `50 to 100` examples per option. The model does not reason across paragraphs, do arithmetic, or know a synonym it has not been taught. |
| **Online lessons** | From 1.3.1, a `ChoiceField` with more than 8 options keeps the newest 64 online lessons per option (`system1.core.model.MAX_ONLINE_SHOTS_PER_CLASS`). Fields with 8 or fewer options keep 64 exemplar rows per option. `learn()` on a field with more than 8 options recomputes its per-option centroids once per lesson. |
| **Fast paths** | `SystemOneEngine.compile_callable()` raises `ValueError` for what its kernel cannot reproduce: `MultiChoiceField`, hierarchical heads, exemplar banks, Mondrian predictors, and familiarity or prototype gates. `decide_batch` takes its vectorized path only when receipts, the cache, and telemetry are off, every field is a `ChoiceField` or `BooleanField`, the projector has `project_batch` and no `project_with_norm` (which excludes `TfidfProjector` and `PragmaticCompositeProjector`), and no head has an exemplar bank or learned prompt overrides. Otherwise, including on online-taught skills, it calls `decide` once per prompt. |
| **Concurrency** | An engine holds a lock for each decision, so threads sharing one engine do not add throughput. Use one engine per process to use more cores. |
| **MCP** | [`src/system1/integrations/mcp.py`](../src/system1/integrations/mcp.py) defines `SystemOneMCPProxy`, an in-process guard (`handle_call(request, executor)` and `async_handle_call(...)`). [`src/system1/integrations/mcp_stdio.py`](../src/system1/integrations/mcp_stdio.py) provides the runnable `MCPStdioProxy` (`system1 mcp-proxy` or `system1 serve --transport mcp-stdio`). [`src/system1/integrations/mcp_http.py`](../src/system1/integrations/mcp_http.py) provides `MCPStreamableHTTPServer` (`system1 serve --transport mcp-http` or `system1 mcp-proxy --transport http`), which binds to `127.0.0.1` only when explicitly started. The gRPC server is a separate loopback diagnostic entrypoint. |
| **Release status** | `pyproject.toml` classifier: `Development Status :: 5 - Production/Stable`. |

## Latency

All figures are in-memory `decide()` or `learn()` calls with `use_cache=False` unless a row says otherwise.

| Measurement | Shared 4-vCPU Intel Xeon VM | Apple Silicon macOS |
| :--- | :---: | :---: |
| Quickstart skill, `decide()` median (200 calls after warm-up) | `3.1 ms` | `0.214 ms` online, `0.225 ms` reloaded |
| Compiled `astral-sh/uv` replay skill | `0.42 ms` median | `0.23 ms` p50, `0.40 ms` p95 |
| Compiled FDA replay skill | `0.64 ms` median | `0.30 ms` p50, `0.42 ms` p95 |
| Online warm-up, locally answered items | `5.4 ms` median (`16` uv issues), `9.5 ms` median (`4` FDA recalls) | not measured |
| `learn()` on the Quickstart skill | about `7 ms` median | not measured |
| `MCPStdioProxy`, policy `ALLOW` | not measured | `0.314 ms` p50 |
| `MCPStdioProxy`, conformal gate and Ed25519 receipt, no SQLite | not measured | `0.647 ms` p50 |
| `MCPStdioProxy` with `durability_mode="strict_sync"` (`synchronous=FULL` on APFS) | not measured | `101.832 ms` p50 |

- **Hosts.** The VM is a KVM guest (Intel family 6 model 207) with Python 3.12.3 and NumPy 1.26.4. The Apple Silicon runs set `OPENBLAS_NUM_THREADS=1`.
- **Warm-up samples are small.** The FDA warm-up figure covers only `4` locally answered recalls.
- **Ledger durability.** `ActionLedger` defaults to `durability_mode="process_wal"` (`WAL` with `synchronous=NORMAL`) and also supports `group_commit` and `record_coalesced_read_only_execution`.
- **Benchmark table.** The P50 column in the README's encoder comparison is the recorded output of [`benchmarks/quality/evaluate_drop_in_replacements.py`](../benchmarks/quality/evaluate_drop_in_replacements.py) on a third host. It was not re-timed on either host above. Those Instinct artifacts use hashed or TF-IDF features and do not load `LocalNeuralProjector`.
- **Online-taught skills with more than 8 options.** On a synthetic 64-option skill on an Apple M4 Pro, median `decide()` at 100 lessons per option went from `8.05 ms` in 1.3.0 to `0.42 ms` in 1.3.1. See the [changelog](../CHANGELOG.md).

## Skill file size

Size follows the vocabulary and the stored lessons. All figures use compact float16 weight storage.

| Skill | Size |
| :--- | :---: |
| Quickstart skill after its lessons | about `41 KiB` (`42,366` bytes on Apple Silicon at 1.3.1; earlier passes recorded `42,361` and `42,370`) |
| `astral-sh/uv` replay skill | `51.9 KB` (`107.2 KiB` before float16 storage) |
| FDA replay skill | `66.4 KB` (`125.7 KiB` before float16 storage) |
| 64-class HWU64 skills | about `1.8 MiB` and `2.8 MiB` |

## Replay scripts

Both replays learn from labels already on the records. They do not learn from a live LLM. The default reads a cached snapshot, and `--live` fetches fresh data.

- **GitHub issue triage.** [`examples/dogfood/live_github_triage.py`](../examples/dogfood/live_github_triage.py) replays `260` chronologically ordered `astral-sh/uv` issues plus `25` out-of-scope `facebook/react` issues. Teaching labels are the maintainers' labels (`bug`, `performance`, `documentation`, `enhancement`, and CI or build labels), copied through `review_fn`. From a cold start (`100%` escalated) through online warm-up, the compiled `.s1m` skill handles `93.3%` (`56/60`) of the 60-issue held-out set locally, with `100.0%` accepted precision and `96.0%` out-of-scope abstention (`24/25`). `--live` fetches issues through `gh api`.
- **FDA enforcement recall triage.** [`examples/dogfood/live_fda_recall_triage.py`](../examples/dogfood/live_fda_recall_triage.py) replays `297` chronological openFDA recall reports across a 3-field schema (`regulatory_center`, `hazard_class`, and `urgent_class_i_escalation`) plus `25` out-of-scope software issues. The teacher callable returns fields already stored on each recall. On the 72-recall held-out set at 1.3.1 on Apple Silicon it answers `66.7%` (`48/72`) locally, with `95.8%` joint 3-field precision and `100.0%` out-of-scope abstention (`25/25`). An earlier pass recorded `65.3%` (`47/72`) and `95.7%`, so one borderline recall differs between passes. `--live` queries `api.fda.gov`.
- **Teacher auto-cutover demo.** [`examples/drop_in/llm_cutover_dropin.py`](../examples/drop_in/llm_cutover_dropin.py) uses a keyword stub (`upstream_llm_teacher`) as the upstream teacher, not a live model.

## Sample evaluation report

`system1.evaluate()` and `system1 eval` print a report in this layout. The block is one recorded sample (`n=80`). Its latency cell is host-specific, and it is not the 72-recall FDA replay above.

```text
[SYSTEM 1 EVALUATION REPORT] EvaluationReport Schema: FdaRecallTriageSchema (alpha=0.100, n=80)
Recalibration:       ECE 0.0626 -> 0.0575 | NLL 0.2180 -> 0.1767 | T=0.400, qhat=0.4939
--------------------------------------------------------------------------------------------
Overall Accuracy:    76.25%   | Accepted Accuracy:   90.20%   | Conformal Coverage:  71.25%
Fast-Path Coverage:  63.75%   | Ambiguity Abstain:   23.75%   | Unfamiliar (OOD):    12.50%
Calibration ECE:     0.0617    | Brier Score:         0.1787    | Negative Log-Lik:    0.3216
Avg Set Size:        0.97      | Singleton Rate:      79.58%   | Latency p50 / p95:   0.324 / 0.436 ms
Deferral Breakdown:  conformal_ambiguity=19, low_feature_familiarity=5, low_semantic_familiarity=5
--------------------------------------------------------------------------------------------
Field                   Acc  Acc(Acc)  ConfCov  SetSz      ECE    Brier      NLL        Cov/Abs/Unf
--------------------------------------------------------------------------------------------
hazard_class         81.2%    91.4%   81.2%   1.10   0.0935   0.2913   0.5452        72%/18%/10%
regulatory_center    97.5%   100.0%   81.2%   0.81   0.0173   0.0312   0.0610         81%/8%/11%
urgent_class_i_escalation   86.2%    88.2%   82.5%   1.00   0.0742   0.2137   0.3588          85%/8%/8%
--------------------------------------------------------------------------------------------
```

`Acc(Acc)` is accuracy on accepted decisions. `Cov/Abs/Unf` splits each field's traffic into local coverage, in-distribution ambiguity abstention, and out-of-distribution rejection.

## Showcase transcript

[`examples/showcase_break_and_teach.py`](../examples/showcase_break_and_teach.py) compares online teaching against `BAAI/bge-small-en-v1.5` (`67.2 MB` ONNX). The transcript is a prior run, and its millisecond figures are host-specific.

```text
[Setup from 6 examples/option (30 total teacher logs)]
  • Neural Vector Router (`BAAI/bge-small-en-v1.5`) : 67,200 KiB ONNX | Init:  208.8 ms
  • System 1: Instinct (`.s1m` compiled skill)      :   48.6 KiB .s1m | Init:   27.7 ms

ACT 1: ROUTINE TRAFFIC — Replacing 450 ms LLM Calls in ~0.2 ms ($0 API Cost)
  Query: 'Please cancel my monthly subscription and stop billing me' -> LOCAL .s1m (0.356 ms): cancel_subscription ✅
  Query: 'My Visa card was billed twice for the same invoice today'  -> LOCAL .s1m (0.245 ms): refund_duplicate_charge ✅

ACT 2: 'BREAK ME' — 3 Real-World Curveballs Where Static Vector Routers Fail
  [Trap 1: Negation Flip] 'Please do NOT cancel my subscription, I want to upgrade to Pro instead'
    • bge-small-en-v1.5 (4.23 ms, cos=0.80) -> cancel_subscription      ❌ MISROUTED!
    • System 1: Instinct (0.17 ms, fam=13.95) -> upgrade_plan             ✅
  [Trap 2: Out-of-Scope Garbage] 'What is the best temperature to bake sourdough bread in a Dutch oven?'
    • bge-small-en-v1.5 (3.81 ms, cos=0.46) -> upgrade_plan             ❌ MISROUTED!
    • System 1: Instinct (0.16 ms, fam=5.83) -> ABSTAIN_TO_LLM           ✅
  [Trap 3: Heavy Mobile Typos] 'chagred twcie on my vsia crad endign 9921, pls refnud'
    • bge-small-en-v1.5 (3.94 ms, cos=0.67) -> reset_account_access     ❌ MISROUTED!
    • System 1: Instinct (0.16 ms, fam=5.98) -> refund_duplicate_charge  ✅

ACT 3: 'TEACH ME' — Teaching a Brand-New Jargon Term in 1 Line (< 5 ms)
  1. Unseen codeword ('Customer is asking for a Project-Sunburst adjustment on their account'):
     Before : ABSTAIN_TO_LLM (Safe! 0.171 ms)
  2. Teach 1 example: engine.learn(prompt, {'action': 'refund_duplicate_charge', 'urgent': True})
  3. Next ticket ('Please apply the Project-Sunburst adjustment for this workspace'):
     • bge-small-en-v1.5 (Static)   : upgrade_plan (cos=0.73) ❌ MISROUTED!
     • System 1: Instinct (Taught)  : refund_duplicate_charge (urgent=True) in 0.329 ms ✅
```
