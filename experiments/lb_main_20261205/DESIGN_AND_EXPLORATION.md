# PCP Decode Load Balance: Design and Exploration

This document records the motivation, algorithm, key trade-offs, and the full exploration path of the load-balance (LB) policy, from the first version to the final six-scenario validation on the latest main. Results and protocol are in `REPORT_PCP_LB_MAIN_20261205.md`.

---

## 1. Problem: the straggler rank in sharded PCP decode

MRV2 sharded PCP decode assigns each request to an owner rank. The default `round_robin` policy uses the request's decode ordinal:

```
owner(req_i) = i % pcp_size
```

When a small number of very long contexts dominates the batch, this rule puts all of them on one rank. In `single_hot_221K` (PCP=8, batch=64, eight 226K-token requests at indices 0, 8, 16, …), all eight long requests have `i % 8 == 0` and land on **rank 0**:

- rank 0 scans eight long contexts every decode step;
- the other seven ranks only hold 512-token short requests;
- each step's latency is set by rank 0 — a straggler.

Profiling shows the asymmetry is almost entirely the indexer context scan (c-scan): about 1.60 ms/step on the hot group vs 0.84 ms/step on the cold group; MoE and communication paths are nearly uniform. The goal of LB is therefore not "equal tokens per rank", but **moving the long-context scan off a single rank**.

## 2. Design goals and constraints

1. **No extra collectives or device synchronization**: planning uses only scheduler CPU metadata.
2. **Determinism**: every PCP rank derives the same owners independently; no cross-rank broadcast.
3. **Correctness first**: capacity misses, stale plans, or metadata mismatches must fall back safely or fail loudly.
4. **No regression on flat workloads**: concentrated hotspots should gain, flat workloads must stay at parity.
5. **Graph / PP / speculation compatible**: FULL graph buckets, per-stage PP planning, and MTP verify q>1 must work.

## 3. Core design

### 3.1 Cost proxy: `q · c`

Each decode request schedules `q` query tokens, and each query scans `c` computed KV positions:

```
work(req) = q × c
```

Rationale:

- after top-k selection, sparse attention cost is approximately linear in context length;
- the indexer c-scan is the dominant asymmetric cost;
- with uniform q (plain decode q=1, GLM MTP verify q=k+1), the common q factor cancels in ordering and in the guard ratio, reducing to a pure `c` layout;
- with mixed q (draft trimming, finishing requests), `q·c` keeps the guard honest instead of accepting a proxy-flattened but actually imbalanced layout.

An earlier dense proxy `q*c + q*(q+1)/2` was removed after experiments showed identical layouts under uniform q and no benefit for mixed q; a 500-batch mixed-q scan showed the linear guard accepted 372 bad layouts (proxy 1.01, true 1.29) while `q·c` accepted only 221. The dense variant was deleted (about −34 lines).

### 3.2 Greedy placement: rows first, scan sum breaks ties

Process decode requests in descending `work` and place each on the feasible rank with the smallest key:

```
key(rank) = (decode rows on rank, accumulated work on rank)
```

- **Rows first** keeps decode row counts even, so FULL graph buckets align across ranks.
- **Work sum breaks ties**, moving long requests away from the hot rank.

Requests are visited in a stable order and rank ties are broken by rank index, so all ranks derive identical owners without communication.

### 3.3 Capacity constraints

A candidate rank must satisfy:

- row capacity: `prefill_rows + decode_rows < local_request_capacity`, bounded by local input buffers and block-table rows;
- token budget: `prefill_tokens + decode_tokens + q <= token_capacity`, where

```
token_capacity = min(ceil(factor × total_scheduled_tokens / pcp_size), local_token_buffer)
```

`factor` defaults to 1.5 and is a soft budget relative to the global per-rank average; physical buffer and graph capacities remain hard limits.

- requests are never split across owners;
- prefill keeps the upstream sharding split and only reserves capacity;
- if any request cannot fit, or prefill already exceeds the budget, the whole layout falls back to `round_robin`.

### 3.4 Flatten guard

Greedy placement alone is insufficient. Total scan work is invariant to placement, so **flattening always raises the per-rank mean**. If the new peak is still far above the mean, the peak was not actually removed — every rank simply pays part of it.

A layout is kept only if:

```
max(new_work) < max(round_robin_work)          # peak must strictly drop
max(new_work) <= (1 + τ) × mean(new_work)      # new peak must approach the mean
```

with `τ = pcp_decode_balance_flatten_guard_tau`, default **0.10**.

Measured sign changes match the design:

- `hot_quarter_245K`: post-LB max/mean ≈ 1.02, gain +4.00%;
- `single_hot_254K`: post-LB max/mean ≈ 3.9, the peak cannot be removed; LB loses −2.96% without the guard, but the guard rejects it and the result is parity;
- `single_hot_442K`: max/mean ≈ 7.94, guard falls back to RR, avoiding the legacy −1.60%.

An early "mean guard" compared sums; it was always false because total work is placement-invariant. That design error was corrected during exploration.

### 3.5 Plan snapshot and dispatch consistency

The plan decides both placement and graph sizing; they must agree.

`PCPDecodePartitionPlan` is a frozen per-step snapshot containing:

- `req_ids`, `num_scheduled_tokens`, `is_prefilling_np`, `cost_context_lens`;
- `owner_ranks`;
- per-rank token counts, decode request counts, prefill segments, local rows;
- `max_num_tokens`, `max_num_local_rows`.

Flow:

1. `model_runner` builds `cost_context_lens` from scheduler cached/new request metadata and calls `prepare_decode_partition`; it reads no device tensors, waits on no events, and adds no collectives.
2. `get_num_tokens_for_dispatch` / `get_num_reqs_for_dispatch` return the plan's two maxima for graph/DP dispatch.
3. `partition_batch` validates request order, scheduled tokens, and the effective phase mask, then exposes `owner_ranks` to `_iter_rank_chunks`.
4. `validate_decode_dispatch` checks final descriptor capacities; any mismatch clears the plan and raises instead of silently changing placement.

**Effective phase mask**: upstream may reclassify a one-token prompt tail as decode work via `_dispatch_prefill_runs_as_decode_np`. Planning, dispatch validation, and partitioning must all use the same effective mask.

### 3.6 PP and speculation

- Each PP stage derives the plan independently from shared scheduler counts; determinism keeps owners identical.
- If a stage loses its plan under PP>1 + speculation + decode work, it **fails loudly** rather than silently falling back to RR, which would misalign cross-stage rows.
- Fixed-query verification (e.g. MTP q=4) can use LB directly; adaptive verification steps skip planning.
- Scheduler counts may be optimistic under asynchronous speculation; they are used for placement cost only. Execution-length corrections, positions, sampling, and draft restoration are unchanged.

### 3.7 Configuration

Three keys in `--additional-config`:

```json
{
  "pcp_decode_balance_policy": "load_balance",
  "pcp_decode_balance_token_factor": 1.5,
  "pcp_decode_balance_flatten_guard_tau": 0.10
}
```

| Key | Meaning |
|---|---|
| `pcp_decode_balance_policy` | `round_robin` (default) or `load_balance` |
| `pcp_decode_balance_token_factor` | finite ≥ 1.0; candidate rank token budget factor |
| `pcp_decode_balance_flatten_guard_tau` | finite ≥ 0; flatten-guard threshold |

Code locations (all in vllm-ascend):

| Location | Role |
|---|---|
| `vllm_ascend/worker/v2/pcp_manager.py::_balance_decode_owners` | proxy, greedy placement, capacity, flatten guard |
| `prepare_decode_partition` | build the frozen plan |
| `_iter_rank_chunks` | entry gate and owner-based sharding |
| `get_num_tokens_for_dispatch` / `get_num_reqs_for_dispatch` / `validate_decode_dispatch` | graph/DP dispatch and consistency checks |
| `vllm_ascend/worker/v2/model_runner.py` | cost construction and planning trigger |
| `vllm_ascend/ascend_config.py` | config fields and defaults |
| `vllm_ascend/patch/worker/patch_model_runner.py` | MRV2 wiring |
| `tests/ut/worker/test_pcp_decode_balance.py` | 31 unit tests |

## 4. Exploration path

### Phase A: problem localization and legacy LB (§15–§19)

The early LB used a cost heuristic without a flatten guard:

- `single_hot_221K` reproduced **+9.08%**;
- but `PCP16 single_hot_254K` bf16 **−2.96%**, int8 **−5.21%**, `single_hot_442K` **−1.60%**, `quarter_221K int8` only +1.47%.

Profiling (§19) attributed the asymmetry to the indexer c-scan. Flattening lowered the peak but taxed every rank; dtype compression shrinks the removable peak linearly, explaining the worse int8 results. Conclusion: a guard that removes the real peak without spreading an unremovable one is required.

### Phase B: new LB and the seven-scenario scorecard (§20–§23)

New design:

- linear proxy `work = c` (q not yet included);
- rows-first greedy with scan-sum tie-breaking;
- guard `max ≤ 1.10 × mean`, plus a strict peak reduction requirement.

Historical scorecard (median):

| Scenario | Legacy LB | New LB |
|---|---:|---:|
| single_hot 221K | +9.08% | **+8.35%** |
| hot_quarter 245K | +4.00% | **+4.00%** |
| hot_quarter 221K int8 | +1.47% | **+1.35%** |
| PCP16 single_hot 254K bf16 | −2.96% | **−0.02% (parity)** |
| PCP16 single_hot 254K int8 idx | −5.21% | **+0.02% (parity)** |
| single_hot 442K int8 | −1.60% | **−0.25% (parity)** |

Winners retained, losers returned to parity, no new regressions.

### Phase C: speculation (MTP) (§24–§27, q·c upgrade)

- Removed the conservative "PP>1 + speculation → RR" gate and added fail-loud plan-loss handling.
- Smoke tests on PP=1/PP=2 confirmed identical owners across stages and identical output token sets.
- The first MTP result (+0.58% / +0.47%) was a geometry artifact: MTP verification reduced the steady batch to 4-hot/batch-32, the guard rejected every layout, and LB never moved owners. The result was RR-vs-RR noise and was corrected.
- With `single_hot_127K` at 8-hot/batch-64, MTP3 gave **+0.05%** on two nodes — parity. MTP verify `q≡4` raises per-request step cost and dilutes the relative hotspot imbalance.
- The proxy was upgraded from `c` to `q·c` (31 unit tests). The 127K MTP rerun gave **+0.88%**, within node noise of +0.05% — no regression.
- ngram speculation was explored for real mixed q: ngram proposals need repeated context patterns, while the dataset uses random tokens, so the hit rate is ≈0 and q degenerates to 1. Building repeated n-grams would couple acceptance rate with content and break the ABBA single-variable principle. The path was abandoned.

### Phase D: the post-rebase "gain disappeared" campaign (§29–§40)

After rebasing the LB stack onto the latest main, the §21 geometry measured only **−0.20%**, contradicting the pre-rebase +8.35%. A long attribution campaign followed:

- profiling (§30): the c difference was still 55×, but the indexer cost difference was only **258 µs** against a 63.7 ms step — an upper bound of about **0.4% TPOT**;
- PR ablation, operator migration, a 28-PR framework ladder, vllm-side ladders, and checkpoint bisection (§31–§40): operators innocent, framework PRs all alive, vllm commits all alive; transition checkpoints livelocked under the 0.34 pairing and could not be measured. The conclusion at the time was "paired evolution of the two repos removed the gain, and no single culprit commit exists".

**That conclusion later turned out to be a false negative.** See Phase E.

### Phase E: root cause — LB idle at DCP=1 (§44)

The rebased `_iter_rank_chunks` entry had been written as:

```python
if self.dcp_world_size <= 1:
    yield from super()._iter_rank_chunks(...)
    return
```

The experiment topology is **DCP=1**. Therefore:

- the plan was still built (trace showed balanced owners and `has_plan=True`);
- the entry immediately fell back to upstream RR;
- local partitions did not match the plan (`local_matches_assignment=False`), so execution was RR.

The Phase D profile had measured RR vs RR; both the 258 µs explanation and the "gain disappeared" attribution were contaminated. Earlier parity results (§41/§43) were invalidated.

Fix:

```python
if not self.is_decode_sharded:
    yield from super()._iter_rank_chunks(...)
    return
```

Rerun on the same pairing: RR 869.05 vs LB 938.70 → **+8.01%**, consistent with the remote branch's +7.76% and the old base's +8.87%.

Two additional integration fixes:

1. Plan construction uses the effective phase mask (`apply_prefill_as_decode_mask(..., _dispatch_prefill_runs_as_decode_np)`), fixing `PCP partition metadata changed` caused by one-token prompt-tail reclassification.
2. Dispatch metadata validation uses the same effective mask, fixing the subsequent `PCP dispatch metadata changed`.

Methodology lesson: **verify that the local partition matches the plan** (trace `local_matches_assignment` or per-rank partitions); a balanced plan does not imply an effective layout.

### Phase F: final six-scenario validation on the latest main (§45)

Final pairing:

- vllm-ascend latest main `cae9b2175` + 8 LB commits + 3 integration fixes (branch `pcp_decode_load_balance_latest_fix`, code head `05a6a594c`);
- vllm Main2Main pin `65ada0c40`;
- CANN 9.3 nightly, `VLLM_VERSION=0.34.1`;
- dual-node ABBA, 3 waves per arm, 12 waves per policy.

| Scenario | RR (tok/s) | LB (tok/s) | Δ (95% CI) |
|---|---:|---:|---:|
| single_hot 221K | 868.34 | 934.27 | **+7.59%** [+7.32, +7.88] |
| hot_quarter 245K | 931.15 | 962.39 | **+3.35%** [+3.22, +3.49] |
| hot_quarter 221K int8 | 495.59 | 502.63 | **+1.42%** [+1.18, +1.65] |
| single_hot 254K bf16-idx | 929.64 | 929.61 | **0.00%** [−0.29, +0.28] |
| single_hot 254K int8-idx | 930.30 | 937.70 | **+0.80%** [+0.12, +1.52] |
| single_hot 442K | 265.17 | 266.61 | **+0.54%** [−0.18, +1.31] |

All waves had zero preemptions, verified prefix caching, and valid steady windows. The latest main retains the LB gain; the earlier "zero gain" was a false negative caused by integration bugs, not by upstream evolution.

## 5. Experiment summary

| Line | Conclusion | Status |
|---|---|---|
| Legacy LB (no guard) | +9% on hotspots, but clear regressions on PCP16 254K / 442K | superseded |
| New LB seven scenarios (§20–§23) | winners retained, losers at parity, no new regressions | valid |
| MTP PP1/PP2 + gate removal (§24–§25) | guard rejected the 4-hot geometry; LB never moved owners | invalidated (noise) |
| MTP3 127K 8-hot (§27) | parity with RR, +0.05% | valid |
| q·c proxy upgrade | 31 tests green, 127K rerun +0.88%, no regression | valid |
| ngram mixed q | dataset has no repeated patterns; q degenerates to 1 | abandoned |
| Rebase attribution ladders (§29–§40) | at the time: paired evolution, no single culprit | invalidated (LB idle) |
| Remote branch rerun (§42) | +7.76% | valid (supporting) |
| DCP=1 gate fix (§44) | +8.01%, consistent with history | **definitive** |
| Latest-main six scenarios (§45) | +7.59 / +3.35 / +1.42 / 0.00 / +0.80 / +0.54% | **final** |

## 6. Boundaries and untested paths

- **Adaptive verification**: steps using adaptive verification skip planning and keep the upstream layout.
- **End-to-end mixed q**: `q·c` has unit-test and scan evidence, but no end-to-end performance run with real mixed q (e.g. ngram).
- **PP + speculation**: fail-loud instead of cross-stage hash broadcast.
- **DSpark/DFlash + PP**: not validated; only MTP is covered.
- **Hardware**: experiments are on 16-card A3; operator cost structures differ on other platforms.
- **Absolute TPS**: tied to the image/pin pair; compare deltas within a pairing.
- **Guard threshold**: `τ=0.10` is an empirical choice, not a theoretical optimum.

## 7. How to verify LB is actually active

1. `pcp_decode_balance_policy=load_balance` in the launch configuration;
2. `has_plan=True` in trace/logs;
3. **local partitions match the plan** (`local_matches_assignment=True`, or per-rank owner inspection);
4. `preemptions=0`, `prefix_cache_verified=true`, and cache hit ratio matching the dataset manifest;
5. only then can a TPS delta be attributed to LB.