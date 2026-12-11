# System Design: Coal Tar Hydrocracking Fixed-Bed Denitrogenation Engine

## 1. Engineering Objectives

Industrial coal tar hydrocracking units operate multi-tier fixed-bed reactors under elevated temperature (380–430 °C) and high hydrogen partial pressure (12–19 MPa). Telemetry arrives asynchronously across parallel reactor trains and catalyst bed tiers, occasionally accompanied by bypassed-bed placeholder frames, delayed laboratory nitrogen assay retractions, or rapid coking excursions.

This engine enforces three core invariants:

1. **Topology-Independent Numerical Parity**: Processing the same active catalyst observations one-by-one, in micro-batches, as a full batch, in shuffled order, across deterministic shards, or interleaved with bypassed padding produces bit-identical quantized moments, fold digests, and updated model parameters.
2. **Numerical Stability Under Industrial Baselines**: Process temperatures and nitrogen concentrations carry large baselines relative to operational variance, and coking risk scores can span extreme magnitudes. Exact shifted central moments, rational reduction, and max-shifted weight normalization prevent cancellation loss, overflow, and divide-by-zero failures.
3. **Atomic Multi-Subsystem Rollback & Concurrency Fencing**: Every committed batch advances a persisted SQLite WAL checkpoint spanning scaling statistics, rational fold totals, optimizer weights, and drift baselines. Rollbacks restore all four subsystems atomically under a monotonically increasing generation fence and discard any uncommitted micro-batch gradient buffers.

## 2. Acyclic Module Dependency Graph

Cross-module imports are restricted to public package exports and explicit contract/service boundaries:

- `catalyst_bed_slice` -> standard library only
- `denitro_scale_norm` -> `catalyst_bed_slice`
- `reactor_shard_fold` -> `denitro_scale_norm`
- `hydro_grad_accum` -> `denitro_scale_norm`
- `coking_drift_gate` -> `catalyst_bed_slice`, `reactor_shard_fold`
- `bed_ckpt_ledger` -> standard library only (`sqlite3`)
- `train_eval_window` -> `catalyst_bed_slice`, `denitro_scale_norm`, `coking_drift_gate` (contracts)
- `hydro_replay_bench` -> all seven domain subpackages above
- `pipeline` -> coordinates the seven runtime subpackages
- `http_api` -> `pipeline`, `hydro_replay_bench`
- `cli` -> `pipeline`, `http_api`, `hydro_replay_bench`

## 3. Numerical & Persistence Architecture

### 3.1 Shifted Central-Moment Scaling
Each feature accumulator records `(count, anchor, shifted_sum, shifted_sq_sum)` using exact rational fractions anchored to the first canonically sorted active bed observation. Merging two batch accumulators rebases the second accumulator into the first anchor frame algebraically via exact shift polynomials, preserving full precision even when baseline temperatures exceed `1e7` above variance scale. Zero-variance and empty-bed slices safely fall back to unit scaling (`1.0`) with zero normalized residuals.

### 3.2 Exact Rational Fold & Retraction
Scaled feature sums, squared sums, weighted targets, and feature-target cross-products are reduced in exact rational arithmetic and quantized to 11 decimal places (`ROUND_HALF_EVEN`) at readout time. Late-bed retractions compute exact negative rational deltas and remove retracted sample identifiers, verifying against duplicate retractions and reproducing the exact readout state as if the retracted rows were never ingested.

### 3.3 Micro-Batch Gradient Staging & Damped Step
Micro-batch gradients are evaluated against frozen step-start parameters and accumulated in exact rational sums inside a staged buffer. Finalization averages gradients by total active weight, adds L2 regularization on feature weights, clips by L2 norm threshold, applies a cycle-decay learning rate schedule, and updates parameters with diagonal second-moment damping. Any rollback restores committed parameters and wipes the staged buffer immediately.

### 3.4 SQLite WAL Ledger & Generation Fencing
`BedCheckpointLedger` initializes `PRAGMA journal_mode=WAL` and executes all state transitions within explicit `BEGIN IMMEDIATE` transactions across three normalized tables: `bed_generations`, `catalyst_commits`, and `retracted_beds`. Optimistic generation checks reject stale writers (`409 Conflict`). Replaying a `batch_key` with an identical payload digest returns the cached commit receipt without double-application, whereas reusing a `batch_key` with a different payload digest raises a conflict error. Rollbacks mark superseded generations as `rolled_back` and issue a fresh monotonic generation ID carrying the restored snapshot so stale workers holding earlier generation tokens are fenced out. Each generation row also carries an optional fifth snapshot (`eval_json`) persisting the per-train evaluation window described below; older databases are migrated in place via `ALTER TABLE ... ADD COLUMN eval_json`.

### 3.5 Per-Train Evaluation Windows & the Deterministic Merge Barrier
`train_eval_window` exists because the online chain (§3.1–§3.3) is intentionally sequential: scaling statistics, fold readouts, and gradient steps all depend on commit boundaries, so a batch split by a service interruption or arriving out of order cannot reproduce the whole-batch result, and globally mixed scaling lets a high-nitrogen train skew a low-nitrogen train's evaluation.

The window engine therefore keeps, per `reactor_train`, an exact sufficient-statistic accumulator over valid active readings only (bypassed, non-finite, and beyond-cutoff rows never enter): unweighted shifted central moments per feature (mirroring `denitro_scale_norm`) plus weighted raw fold sums `Σw, Σw·x, Σw·x², Σw·t, Σw·x·t` (mirroring `reactor_shard_fold`, but unscaled). All arithmetic runs in exact 50-digit decimal form and merges associatively and commutatively, so the merged state is a pure function of the accumulated sample *set* — independent of split points, arrival order, and crash/resume boundaries. Retraction subtracts the same sums exactly; sample-identity validation stays upstream (intake dedup, fold committed-ID checks, ledger batch-key idempotency), keeping the reducer O(trains) in memory.

Evaluations are derived on demand from the merged state: per-train scaling statistics come from that train's own moments only, and the scaled fold readout is recomputed algebraically (`Σw·z = (Σw·x − μ·Σw)/σ` etc.) with the same 11-decimal quantization, yielding bit-identical results to a whole-batch legacy computation — for any train in isolation and for the merged fleet. Each train's coking index and quarantine flag are likewise computed from its own merged means against the configured baselines.

**Merge-barrier policy.** Because the barrier is result-neutral, its placement is purely an operational cost decision, never a correctness one. The engine materializes a window (closes the reporting round and resets pending cursors) when any of three deterministic triggers fires, and reports the rationale with every decision:

1. `sample_budget` — pending samples reach `window_max_samples`: materialize to bound memory and amortize evaluation cost (backstop, never a wait).
2. `train_completeness` — every *known* train has reported since the last materialization (and pending ≥ `window_min_samples`): ready trains are never held waiting for laggards; silent trains simply fall into the next window, and their late data still merges into the identical cumulative evaluation.
3. `read_pull` — an evaluation is requested while samples are pending: materialize lazily on read rather than blocking the submit path.

The submit path thus never waits for stragglers (no "wait for all trains" semantics) and never pays per-train evaluation cost on every commit (evaluation is O(trains), derived at read or materialization time). The legacy online chain in `commit_batch` is preserved unchanged for compatibility; the window engine runs alongside it and is the authoritative, split-invariant evaluation surface exposed via commit responses, `GET /api/v1/beds/state`, and `GET /api/v1/beds/eval`.

## 4. Phase-2 Extension Hooks

1. **Multi-Campaign Regeneration Lineage**: Extend `bed_generations` with a `catalyst_campaign_id` foreign key to preserve historical coking curves across catalyst reload cycles without resetting audit lineage.
2. **Coupled Co-Conversion Heads**: Generalize the four-feature single-target predictor in `hydro_grad_accum` to multi-output parameter matrices for joint hydrodenitrogenation and hydrodesulfurization rate estimation.
3. **Incremental Historian Streaming**: Attach a watermarked feed adapter upstream of `CatalystBedSlicer` to emit automated retraction requests when laboratory chromatography assays supersede online analyzer estimates.
