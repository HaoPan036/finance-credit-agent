# finance-credit-agent

An open, reproducible reinforcement learning (RL) research scaffold. It investigates whether
finance-native **step-level credit assignment** improves a multi-step tool-using LLM agent over
outcome-only **GRPO** and terminal-outcome **StepPO**.

> **Research scope:** This repository is an academic RL research framework for credit assignment,
> point-in-time leakage prevention, and statistical evaluation under a limited interaction budget.
> It is not a live or commercial trading system. Intermediate results are research observations. Do
> not interpret them as evidence of market trading profits.

## What is implemented

- **Point-in-time tool environment:** Historical market observations pass a strict
  `available_at <= as_of` gate. The shared `PortfolioLedger` applies next-open execution, commission,
  and slippage to agents and baselines.
- **Agent-R1 / StepPO integration:** The project uses a locked
  [Agent-R1](https://github.com/AgentR1/Agent-R1) submodule. Local extensions keep trainer changes
  outside the upstream code.
- **M1 and M2 screening:** M1 distributes a terminal financial score across realized steps with
  exact reward conservation. M2 adds session-aligned sibling action-family credit to the actor
  advantage after GAE.
- **Reproducibility controls:** Frozen run contracts, SHA-256 data manifests, leakage and
  determinism checks, and structured run evidence.

## Experimental ladder and M2 mechanism

The proposed formal comparison is:

| Arm | External training reward | Role |
| :--- | :--- | :--- |
| **`A1`** | Terminal net return | Outcome-only GRPO reference |
| **`A2`** | The same terminal net return | Critic + GAE + GSPO StepPO control |
| **`A3-M0`** | Terminal financial score `A_fin` | Terminal-objective control |
| **`A3-M1`** | Conserved immediate rewards `A_fin / T` | Reward-timing control and required M2 baseline |
| **`A3-M2`** | The same M1 base rewards, plus actor-only post-GAE `eta * S` | Candidate step-level credit method |

This table specifies the proposed formal comparison. The screening runtime implements terminal-only
A2 and paired M1/M2 screening. A3-M0 is not part of the current screening, and the formal five-arm
comparison is incomplete. State/regime conditioning and counterfactual credit remain research
directions.

**Implemented M2 pools session-aligned siblings by action family.** Four trajectories from the same
episode occurrence and policy snapshot are aligned by advancing decision session. At each session,
M2 groups `buy`, `sell`, `hold`, and `abstain` actions:

```text
S_t = mean(Y among siblings choosing action family a_t) - mean(Y across all four siblings)
U_t = StepPO-GAE(M1 base rewards, critic values)
A_t = Whiten_step(U_t + eta * S_t)
```

The diversity gate requires at least two legal advancing action families in a session. The residual
is zero on `retrieve`, `compute`, and invalid steps, and when all siblings choose the same action
family. These steps keep their M1/GAE signal. `S` does not enter rewards or critic targets, and it is
not passed through GAE a second time. The signal groups actions by family. It does not condition on
the full portfolio state, stock symbols, or target weights. It is a relative terminal-outcome signal,
not an identified causal contribution.

Current screening uses terminal score `Y` from the
[`benchmark_scale_v2` scorer](src/rewards/screening.py) and conserved `Y / T` base rewards. This `Y`
has a different definition from the formal ladder's `A_fin`. The implementation is in
[`src/agents/screening_runtime.py`](src/agents/screening_runtime.py) and
[`src/rewards/sibling_credit.py`](src/rewards/sibling_credit.py).

## Completed stages and current limits

- **A3-M1 wiring smoke:** One real H100 trainer step completed with critic and actor updates,
  followed by validation. This confirmed optimizer wiring. See the
  [2026-09-02 report](docs/2026-09-02_H100_A3_M1_WIRING_SMOKE_RESULTS.md).
- **Latest recorded GPU pilot — 2026-10-04:** M1 and M2 each completed two training updates and
  final Train evaluation. All 72 planned trajectories completed. M2's mean net return exceeded M1
  by `0.0830` percentage points in greedy evaluation and `0.0948` percentage points in sampled
  evaluation. The pilot used one seed and Train windows. It started from a common SFT v3 checkpoint,
  but did not evaluate the standalone SFT policy. It also did not include A1 or formal Valid/Test
  evaluation. These results do not establish a stable M2 advantage. See the
  [full report](docs/2026-10-04_M2_GPU_HANDOFF_PILOT.md) and
  [saved evidence snapshot](docs/results/2026-10-04-backup/README.md).
- **Next recorded step:** Prepare the four-round common invalid-action penalty comparison. The
  October 4 handoff reports that this follow-up had not started.
- **Artifact scope:** Model weights, optimizer states, raw data, and full rollout collections remain
  outside Git. The repository contains selected evidence snapshots and hashes. A source checkout
  alone does not restore a completed training run.

## Reproducibility and data boundaries

- **Upstream stack:** Agent-R1 submodule commit `b124aa46534cbf2fb8bc8af11405774984c42ac7`
  (2026-07-21); `verl` exactly `0.7.0`. Do not edit `third_party/` or upgrade the GPU stack
  independently.
- **StepPO method reference:** [arXiv:2604.18401v4](https://arxiv.org/abs/2604.18401v4)
  (2026-06-21). This citation fixes the referenced method; the Agent-R1 commit fixes the executable
  implementation.
- **Final OOS source:** [`ChenYXxxx/stockbench`](https://github.com/ChenYXxxx/stockbench), repository
  commit `ce8b2b3483590646ad3b650ac8221f43f76fd091`, storage tree
  `f9553f735d6bd2d797541bec519cbd8028adee40`. The 1,660-file OOS raw-manifest SHA-256 is
  `8b48fc7d50f4ecdbc49e920eb83d72df02b9a56d4365bce7f0db6bb4a342bd1f`; the 83-session XNYS list
  SHA-256 is `d272656019d9f7a856444ac903a7a6da9d5377987214d00691600b655df56860`.
- **Temporal leakage:** Every market observation enforces `available_at <= as_of`. News and
  unaudited current-fundamentals caches are disabled. Git ignores local `.env` files; keep API
  credentials in those files.
- **Shared accounting and splits:** `PortfolioLedger` applies the same next-open fills, commission,
  and slippage to agents and baselines. Final OOS uses the pinned StockBench source and remains
  closed to training and tuning.

Every training command injects `agent_r1_commit`, `repo_commit`, and `data_version` into the Hydra
configuration and writes structured evidence under `runs/<run_id>/`. Formal training refuses a dirty
or uncommitted repository.

## Where to start

- [`RESEARCH_BRIEF.md`](RESEARCH_BRIEF.md) — research question, method ladder, and evidence boundaries.
- [`EVAL_PROTOCOL.md`](EVAL_PROTOCOL.md) — data splits, baselines, statistical tests, and stop/go rules.
- [`M2_V1_PREREGISTRATION.md`](M2_V1_PREREGISTRATION.md) — M2 screening specification and analysis
  plan; discussion draft.
- [`PAPER_MATRIX.md`](PAPER_MATRIX.md) — experiment registry for baselines, RL runs, and ablations.
- [`docs/COLLABORATION.md`](docs/COLLABORATION.md) — maintainer workflow and handoff conventions.
- [`docs/2026-10-04_M2_GPU_HANDOFF_PILOT.md`](docs/2026-10-04_M2_GPU_HANDOFF_PILOT.md) — latest
  recorded GPU pilot.
- [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) — current progress and next step.

## Project map

```text
configs/                  frozen assumptions, arm configs, and Agent-R1 flow recipes
src/data/                 frozen daily-data adapters and mandatory as_of gate
src/env/                  next-open ledger, BaseTool registrations, TradingEnv plugin
src/rewards/              A_fin, screening scorer, M1 rewards, and legacy strategy interfaces
src/rewards/sibling_credit.py session-aligned sibling action-family residuals for M2 screening
src/agents/               three training entrypoints, hash capture, Agent-R1 flows
src/agents/screening_runtime.py post-GAE M2 actor credit, shared penalty option, and diagnostics
src/agents/credit_evidence.py A3 step-credit persistence and fail-closed trajectory summary
src/evaluation/           shared metrics/baselines and three standard figures
tests/                    leakage, accounting, reward, environment, and metric specifications
scripts/run_queue.sh      fail-closed disabled queue; G1 uses the direct launcher
scripts/watchdog.py       collapsed-reward/repeated-output process watchdog
scripts/fetch_history.py  freeze yfinance/Stooq train+valid inputs and checksums
scripts/build_smoke_manifest.py generate the deterministic history-only G1 manifest draft
scripts/build_formal_manifest.py generate the frozen 441/60/1 formal manifest draft
scripts/freeze_benchmarks.py generate shared-ledger benchmark NAV + checksum
configs/episode_manifest.smoke.candidate.yaml frozen G1 candidate; reviewed copy stays local/ignored
configs/smoke_a3_m1_1p7b.yaml hash-bound A3-M1 wiring-only resource configuration
configs/episode_manifest.reviewed.yaml collaborator-reviewed 441/60/1 formal manifest
scripts/run_t2_probe.py   disabled legacy OOS entrypoint retained for audit history
scripts/run_t2_v2_probe.py run the frozen history-only T2 v2 probe and write bound evidence
configs/t2_v2_result.json repository T2 v2 aggregate result bound by SHA-256
scripts/verify_h100_stack.py pinned-version and real FlashAttention CUDA acceptance
runs/                     ignored local preflight/training evidence, one directory per run
third_party/agent-r1/     read-only locked submodule
```

`RESEARCH_BRIEF.md` and `EVAL_PROTOCOL.md` are maintained research/protocol documents, not generated
by code. The research brief remains labeled **DRAFT**; approved execution boundaries are recorded
in dated protocol and screening amendments, rather than inferred from the proposed formal ladder.
`EVAL_PROTOCOL.md` preserves the substantive v0.1 protocol and its dated amendments. V0.3 freezes
the train-only reward rule, event-anchored regimes, T2 v2, and the narrow G1 exemption; v0.6 replaces
the old full-OOS smoke with the Valid-derived shadow test and requires structured local and direct
optimizer-update evidence; v0.7 defines the exact-model, prompt, evidence and validation-identity
gates used by G1 and was approved offline by both collaborators on 2026-08-30; v0.9 records the
history-only T2 v2 implementation and its 2026-09-01 execution evidence; v1.0 records the reviewed
formal manifest, v1.1 freezes the four-configuration A3/M1 comparison, and v1.2 records the A3-M1
implementation and successful wiring smoke without authorizing formal training. No agent or digital
signature substitutes for human review. New protocol changes require another recorded amendment.

## CPU quick start

```bash
git submodule update --init --recursive
uv sync --frozen
uv run --no-sync pytest
uv run --no-sync python -m src.agents.arm_a1 --config configs/smoke_1p7b.yaml --dry-run
```

The default `uv sync` is CPU-only. GPU libraries live exclusively in the `gpu` optional extra; see
[`SETUP.md`](SETUP.md) for clean-clone commands and
[`docs/H100_COMPATIBILITY.md`](docs/H100_COMPATIBILITY.md) for the pinned wheel/hash contract and
H100 evidence boundary.

## Data safety model

`StockBenchAdapter.get_observations(as_of)` is the only public observation read method. It always
enforces `available_at <= as_of`; no raw/all-data accessor exists. The frozen protocol uses:

- an offline yfinance 1.6.0 snapshot (Stooq is the allowed fallback) for the full-session train and
  validation windows, with actual provider, version, retrieval time, and checksums recorded; and
- `storage/parquet/{TICKER}/day/*.parquet` from the pinned StockBench tree only for the indivisible
  2025-03-03…2025-06-30 final OOS window.

V1 disables news. `retrieve` is limited to gated market data, audited point-in-time fundamentals,
and technical indicators computed causally from already available historical prices. Existing
“current fundamentals” caches are **not** considered PIT and remain disabled unless every field and
its `available_at` semantics pass an audit. The project never invokes StockBench's network-capable
`DataHub` during a run. Daily Parquet sidecars are verified with StockBench's canonical
DataFrame-content hash; data-version manifests independently hash raw Parquet bytes. StockBench
code is Apache-2.0, but Polygon/Finnhub-derived data has no clearly separate redistribution license
in the repository; keep data external under ignored `data/` and obtain a human/legal confirmation.

Train/valid data may overlap Qwen3 pretraining and therefore carries parametric-contamination risk.
That development setup follows common practice in the field but is not claimed as strict OOS; only
the untouched post-cutoff StockBench window supports final OOS claims.

Current leakage-test status:

| Test | Executable status |
|---|---|
| T1 future-price corruption | Implemented; historical retrieval and numeric feature bytes invariant |
| T2 shifted labels | V2 passed on frozen history Train/Valid; bound artifact is revalidated by the formal gate |
| T3 train-only statistics | Implemented; full-sample fits raise `FullSampleFitError` |
| T4 future-document deletion | Implemented; historical retrieval bytes invariant |

## Preparing audited episodes

Yahoo retroactively split-scales historical `Close` even when `auto_adjust=false`. The frozen
yfinance snapshot therefore reverses every later split ratio through 2026-08-24 and rounds
de-adjusted volume to the nearest share to reconstruct contemporaneous nominal OHLCV
(`repair=false`). It has 10,820 files (541 XNYS sessions for each of
20 tickers) and raw-manifest SHA-256
`2612e707446b1c8bcd73ac6583b84558d3c4eddbaa9fc20adf7023c3c8a76c90`. To reproduce it:

```bash
uv sync --frozen --extra gpu --extra data
uv run --no-sync python scripts/fetch_history.py --provider yfinance
```

The deterministic train-only reward calibration has produced
`configs/reward_calibration.pending.yaml`; its values are `epsilon=0.0006887293802216064`,
`risk_lambda=0.9016432557217152`, `drawdown_coefficient=0.09659355421265267`,
`turnover_coefficient=0.02095348253089393`, `turnover_limit=1.0`, and `position_limit=0.3`.
The immutable payload is frozen and both collaborators completed their offline joint review on
2026-08-30; the table records a generic reviewer role and timestamp without publishing personal
identity. No automated agent acts as reviewer. Base config binds only its path and immutable payload
hash. It uses overlapping 21-session train windows and 40
fixed trajectories per window (20 single-stock holds plus 20 cyclic midpoint rotations). Each
penalty is calibrated at no more than 25% of its specified core's mean magnitude. The two limits
are soft reward thresholds: turnover is measured daily and bilaterally, so `1.00` is approximately
a 50% one-way rotation; position is maximum single-name close weight.

Re-verify that review metadata did not alter the frozen payload or train inputs:

```bash
uv run --no-sync python scripts/calibrate_reward.py \
  --config configs/base.yaml \
  --check configs/reward_calibration.pending.yaml
```

The formal manifest generator deterministically resolves 441 overlapping 21-session Train episodes,
60 overlapping 21-session Valid episodes, and one indivisible 83-session Final OOS episode. The
freezer writes equal-weight benchmark NAV through the shared `PortfolioLedger`:

```bash
uv run --no-sync python scripts/build_formal_manifest.py \
  --config configs/base.yaml \
  --output /tmp/finance-credit-agent-formal-manifest-draft.yaml
uv run --no-sync python scripts/freeze_benchmarks.py \
  --draft /tmp/finance-credit-agent-formal-manifest-draft.yaml \
  --output /tmp/finance-credit-agent-formal-manifest-candidate.yaml

# The committed reviewed manifest was promoted with a status-only change after
# both collaborators confirmed the minimal review fields.
uv run --no-sync python scripts/prepare_episodes.py \
  --manifest configs/episode_manifest.reviewed.yaml

# The repository contains the frozen smoke candidate approved offline on 2026-08-30.
# Copy it byte-for-byte to the ignored reviewed path; it never contains Final OOS.
cp configs/episode_manifest.smoke.candidate.yaml \
  configs/episode_manifest.smoke.reviewed.yaml
cmp configs/episode_manifest.smoke.candidate.yaml \
  configs/episode_manifest.smoke.reviewed.yaml
uv run --no-sync python scripts/prepare_episodes.py --config configs/smoke_1p7b.yaml \
  --manifest configs/episode_manifest.smoke.reviewed.yaml

# Do not rerun the legacy T2 probe against StockBench OOS. T2 v2 uses history Train/Valid only.
```

The reviewed manifest raw SHA-256 is
`4a8ff4f3ad8c9305c03aab17f44ebda5c4d493c22b6610a67a70ba238a5a54a3`; its benchmark series
SHA-256 is `a86507384e6806db84066a0cd286cc143664ecddb3c2b851f63562ea45b117b8`.
The local processed result was verified at 441/60/1 rows. See
[`docs/2026-09-01_FORMAL_MANIFEST_RESULTS.md`](docs/2026-09-01_FORMAL_MANIFEST_RESULTS.md) for the
candidate-to-reviewed proof and artifact hashes.

The builder rejects random/overlapping splits and writes the Agent-R1 parquet inputs under ignored
`data/processed/`. The smoke shadow is the nine Valid sessions from `2024-11-14` through
`2024-11-26`, carries wiring-only provenance, and cannot access Final OOS. At launch, every
train/valid row—and every smoke shadow test row—must exactly match the committed manifest,
including dates, opens, benchmark NAV, horizon, and the complete allowed `env_kwargs` key set. The
launcher also recomputes every reviewed benchmark NAV from the frozen raw bars before training. The
same `PortfolioLedger` powers trained arms, equal-weight buy-and-hold, all cash, frozen zero-shot
schedules, and any AlphaQuanter-aligned target schedule.

The legacy real T2 run used its one approved StockBench OOS access and is retained only as historical
evidence: 81 samples, `0.530864` aligned accuracy, `0.518519` shifted accuracy, and artifact SHA-256
`612fe086d380126190aaa23d37a6ee9670eaaf646f993469fc3836ee0c03f347`. StockBench remains closed to
probe reruns, feature selection, and power analysis.

T2 v2 passed on 2026-09-01 using only frozen history Train/Valid data. It pooled per-stock samples,
fit on Train, decided on Valid, detected both ephemeral positive controls, and did not significantly
detect the real pipeline. The real/strong/weak balanced accuracies were respectively `0.499357`,
`1.0`, and `0.595495`; the repository aggregate artifact is
[`configs/t2_v2_result.json`](configs/t2_v2_result.json), with raw-byte SHA-256
`aff81d0af5fb458768abd741264ce312a7c0767884069824a7e309286ea27436`. The formal launcher recomputes
the frozen protocol identity and three-condition verdict from that artifact and fails closed on any
drift. This clears the T2 blocker without proving absence of leakage or authorizing formal training;
see [`docs/2026-09-01_T2_V2_RESULTS.md`](docs/2026-09-01_T2_V2_RESULTS.md). The legacy CLI still exits
before reading configuration or OOS input.

For both sources, the raw manifest includes only the approved symbols and XNYS sessions. Relative
POSIX paths are sorted by UTF-8 bytes; each line is
`<path><TAB><lowercase raw-file sha256><LF>`, including the final LF. History paths are relative to
`data/history/storage`; StockBench paths are relative to `data/stockbench`, hence begin with
`storage/`. A non-dry launcher recomputes both manifests before starting Agent-R1, and every rollout
worker independently recomputes its source manifest on first load before caching the adapter.

## Training and evaluation

```bash
export FCA_VALIDATION_COMMIT=REPLACE_WITH_EXACT_40_CHAR_COMMIT

# Inspect the provisional Hub-ID command and three hashes without a GPU.
# The authoritative final command is written only after preflight resolves the exact local snapshot.
uv run --no-sync python -m src.agents.arm_a1 --config configs/smoke_1p7b.yaml --dry-run

# H100-only preflight; performs no training and never accesses Final OOS.
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m src.agents.arm_a1 \
  --config configs/smoke_1p7b.yaml --preflight-only \
  --expected-commit "$FCA_VALIDATION_COMMIT"

# H100 smoke run with structured local evidence under runs/<run_id>/.
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m src.agents.arm_a1 \
  --config configs/smoke_1p7b.yaml \
  --expected-commit "$FCA_VALIDATION_COMMIT"
```

`scripts/run_queue.sh` is disabled fail-closed for every argument and never invokes `uv`. Until its
stage-aware process-group and signal semantics are redesigned and reviewed, use only the direct
launcher commands above. T2 v2 and the formal manifest gate have passed, but formal runs still
require clean code/data identity, complete preflight, and the remaining arm-specific scientific work.

The protocol-defined G1 is the A1/Qwen3-1.7B smoke and is already `PASSED` at commit `2d48bf6...`.
The A3-M1 wiring smoke is a separate follow-up and is also `PASSED` at commit `fb07e727...`; neither
run is formal scientific training.

`src/evaluation/` computes cumulative/annualized return, Sharpe, Sortino, maximum drawdown, turnover,
cost ratio, benchmark-adjusted return, tool-call count/success, invalid-call and abstain rates, token
consumption, reasoning rounds, and regime columns. It also produces the three standard figures:
reward-vs-step, tool-call success, and normalized equity vs buy-and-hold.

The frozen OOS regimes contain 22 sessions (`2025-03-03`…`2025-04-01`), 5 sessions for the
tariff-crash segment (`2025-04-02`…`2025-04-08`), and 56 sessions (`2025-04-09`…`2025-06-30`).
The five-session tariff-crash metrics are descriptive only and must carry no significance claim.

## Remaining required work

1. **A3 scientific validation:** M1 and session-aligned M2 Train screening are implemented and
   have completed learning comparisons. Resolve the remaining behavior/performance issues, then
   freeze the selected main method, formal integration, budget-matched controls, and M1 superiority
   statistic before formal training. M3 would require a separate implementation and preregistration.
   M1 remains the required matched baseline; an A3-main credit-assignment claim still requires
   passing its preregistered superiority gate.
2. **Disabled modalities:** keep current fundamentals and news disabled unless a later protocol
   amendment defines and reviews their point-in-time fields.
3. **Human line review:** use the offline checklist in `docs/EXPERIMENT_HANDOFF.md` for future-split
   reversal/volume handling, data timing, train-only transforms, and next-open execution. No digital
   signature or separate cryptographic signing workflow is required.
4. **Formal-run readiness:** regenerate the ignored processed Parquet from the committed reviewed
   manifest on the execution host, freeze a clean commit, verify the frozen history and model
   identities on the H100 host, run complete preflight, and preserve `runs/` evidence. G1 has already
   passed and must not be represented as formal scientific training.
