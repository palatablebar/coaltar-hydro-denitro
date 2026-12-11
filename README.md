> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Coal Tar Hydrocracking Fixed-Bed Denitrogenation Engine (`coaltar_hydro_denitro`)

Pure Python 3.11 standard-library engine for fixed-bed coal tar hydrocracking telemetry intake, shift-invariant feature scaling, exact rational multi-bed shard reduction, micro-batch denitrogenation gradient updates, catalyst coking drift gating, and transactional SQLite checkpointing.

## Local Python Verification & CLI Usage

Run the full standard-library test suite directly from the repository root with zero external package installation:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is available in your local environment, you can also run:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows:

```bash
PYTHONPATH=src python3 -m coaltar_hydro_denitro demo
PYTHONPATH=src python3 -m coaltar_hydro_denitro bench --items 300 --batches 15
PYTHONPATH=src python3 -m coaltar_hydro_denitro fault-replay
PYTHONPATH=src python3 -m coaltar_hydro_denitro serve --host 127.0.0.1 --port 8000
```

## Architecture & Domain Modules

The package under `src/coaltar_hydro_denitro/` is organized into eight physically isolated subpackages arranged in an acyclic dependency graph:

- `catalyst_bed_slice`: Ingests fixed-bed hydrocracking telemetry (bed temperature in °C, hydrogen partial pressure in MPa, liquid hourly space velocity in h⁻¹, feedstock nitrogen in ppm, and observed denitrogenation rate), enforces causal run-cycle cutoffs, isolates bypassed/padded slots, rejects non-finite active fields, and performs canonical `(reactor_train, bed_tier, sample_seq)` shard splitting.
- `denitro_scale_norm`: Computes first-active-bed shifted central-moment scaling with exact rational anchor rebasing so high-baseline temperatures and pressures resist cancellation error, while guarding zero-variance and empty-bed states.
- `reactor_shard_fold`: Accumulates weighted feature moments, targets, and cross-products using exact rational arithmetic quantized to 11 decimals on readout, ensuring algebraic equivalence across execution topologies and exact late-bed retraction deltas.
- `hydro_grad_accum`: Stages micro-batch gradients in exact rational form, applies L2 norm clipping, cycle-decay learning rate schedules, and diagonal second-moment damping, while enforcing catalyst generation fencing and wiping staged buffers on rollback.
- `coking_drift_gate`: Monitors cross-batch catalyst coking drift, normalizes per-bed routing weights via overflow/underflow-safe max-shifted exponentials, quarantines severely fouled outlier beds, and fences state by catalyst generation.
- `bed_ckpt_ledger`: Persists multi-module checkpoints in SQLite (`WAL` journal mode, `BEGIN IMMEDIATE` transactions) across `bed_generations`, `catalyst_commits`, and `retracted_beds`, enforcing optimistic generation locks, idempotent batch-key replay/conflict checks, late retractions, and fenced rollbacks.
- `train_eval_window`: Maintains per-train exact sufficient-statistic windows (unweighted shifted moments plus weighted raw fold sums in 50-digit decimal form) and derives deterministic denitrogenation evaluations on demand, so split, out-of-order, and crash-resumed submissions reproduce the whole-batch result bit-for-bit while each train is scaled and assessed only from its own valid readings. A deterministic merge barrier (`sample_budget` / `train_completeness` / `read_pull`) decides when windows materialize and reports its rationale.
- `hydro_replay_bench`: Verifies six-mode numerical parity (`single_item`, `micro_batch`, `full_batch`, `shuffled`, `sharded`, `padded`), executes rollback/retraction fault-replay checks, and profiles bounded linear memory via `tracemalloc` for both the legacy per-chunk chain and the merge-only window path.

## HTTP API & Configuration

Runtime defaults live in `config/defaults.json` (cutoff run-cycle hour, shard count, quantization precision, gradient damping/clipping hyperparameters, coking baselines, merge-barrier thresholds `window_max_samples`/`window_min_samples`, and database path).

The built-in `ThreadingHTTPServer` exposes:

- `GET /healthz`: Liveness status, active generation ID, and SQLite journal mode.
- `GET /routes`: Machine-readable list of registered endpoints.
- `POST /api/v1/beds/commit`: Validate, scale, fold, step gradients, evaluate coking drift, and commit a catalyst telemetry batch with idempotency and optimistic generation checks. The receipt includes the deterministic per-train `evaluation` and the `merge_decision` with its rationale.
- `GET /api/v1/beds/state`: Inspect active generation, step index, quantized feature moments, optimizer weights, staged buffer count, quarantined beds, and the window evaluation summary.
- `GET /api/v1/beds/eval`: Derive the deterministic per-train and overall denitrogenation evaluation from the merged sufficient statistics — identical for whole-batch, split, out-of-order, and crash-resumed submissions of the same valid readings.
- `POST /api/v1/beds/rollback`: Atomically restore checkpoints across ledger, scaler, rational fold, gradient accumulator, drift gate, and evaluation window under a new monotonic generation fence.
- `POST /api/v1/beds/parity`: Run the six-mode numerical equivalence check on provided or synthetic catalyst bed telemetry.

## Phase-2 Roadmap

Planned Phase-2 extensions documented in `docs/DESIGN.md` and `docs/SPEC.md`:

- Multi-campaign catalyst regeneration handoff linking deactivated and regenerated fixed-bed histories.
- Coupled hydrodesulfurization and hydrodenitrogenation multi-target gradient heads.
- Streaming plant historian adapters with watermarked out-of-order laboratory assay ingestion.

## Optional Container Deployment

To launch the HTTP service in an isolated container mapped to host port `18581`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18581/healthz
```
