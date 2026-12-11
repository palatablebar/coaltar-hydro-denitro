"""Command-line entrypoints for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .http_api import HydroApiDispatcher, create_http_server
from .hydro_replay_bench import HydroReplayBenchmarker
from .pipeline import HydroDenitroPipeline, PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level CLI parser for coaltar_hydro_denitro."""
    parser = argparse.ArgumentParser(
        prog="coaltar_hydro_denitro",
        description="Fixed-bed coal tar hydrocracking denitrogenation micro-batch engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run an end-to-end commit, retraction, and rollback demo")
    demo_cmd.add_argument("--db-path", default=":memory:", help="SQLite ledger path")
    demo_cmd.add_argument("--seed", type=int, default=42, help="Deterministic sample seed")

    bench_cmd = sub.add_parser("bench", help="Run throughput, P95 latency, and tracemalloc benchmark")
    bench_cmd.add_argument("--items", type=int, default=300, help="Total bed samples to process")
    bench_cmd.add_argument("--batches", type=int, default=15, help="Micro-batch count")
    bench_cmd.add_argument("--seed", type=int, default=42, help="Deterministic sample seed")

    fault_cmd = sub.add_parser(
        "fault-replay",
        help="Run six-mode parity, shift-invariance, retraction, and rollback fencing suite",
    )
    fault_cmd.add_argument("--seed", type=int, default=77, help="Deterministic sample seed")

    serve_cmd = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer API")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port number")
    serve_cmd.add_argument("--db-path", default=":memory:", help="SQLite ledger path")
    return parser


def run_demo_command(db_path: str = ":memory:", seed: int = 42) -> dict[str, object]:
    """Run deterministic multi-batch commit, late retraction, and rollback walkthrough."""
    base_cfg = PipelineConfig.from_json_file()
    cfg = PipelineConfig(
        cutoff_cycle_hour=base_cfg.cutoff_cycle_hour,
        num_shards=base_cfg.num_shards,
        quantize_decimals=base_cfg.quantize_decimals,
        base_learning_rate=base_cfg.base_learning_rate,
        cycle_decay_rate=base_cfg.cycle_decay_rate,
        l2_regularization=base_cfg.l2_regularization,
        max_grad_norm=base_cfg.max_grad_norm,
        second_moment_beta=base_cfg.second_moment_beta,
        damping_epsilon=base_cfg.damping_epsilon,
        drift_alert_threshold=base_cfg.drift_alert_threshold,
        quarantine_z_threshold=base_cfg.quarantine_z_threshold,
        coking_temp_baseline_c=base_cfg.coking_temp_baseline_c,
        coking_pressure_baseline_mpa=base_cfg.coking_pressure_baseline_mpa,
        db_path=db_path,
    )
    bench = HydroReplayBenchmarker(quantize_decimals=cfg.quantize_decimals)
    samples = bench.generate_synthetic_bed_samples(count=18, seed=seed)
    pipeline = HydroDenitroPipeline(cfg)
    try:
        batch_one = pipeline.commit_batch("demo-batch-01", samples[:10], expected_generation=0)
        batch_two = pipeline.commit_batch("demo-batch-02", samples[10:16], expected_generation=1)
        retraction = pipeline.retract_samples(
            retraction_key="demo-retract-01",
            batch_key="demo-batch-02",
            raw_records=samples[14:16],
            reason="late_chromatography_recalibration",
            expected_generation=2,
        )
        pipeline.stage_uncommitted_micro_batch(samples[16:18], expected_generation=3)
        rollback = pipeline.rollback_to_generation(target_generation=1, expected_generation=3)
        parity = bench.run_six_mode_parity(samples[:12], batch_size=3, num_shards=4, seed=seed)
        return {
            "command": "demo",
            "batch_one_generation": batch_one["generation_id"],
            "batch_two_generation": batch_two["generation_id"],
            "retraction_generation": retraction["generation_id"],
            "rollback_generation": rollback["generation_id"],
            "staged_after_rollback": rollback["staged_buffer_count"],
            "six_mode_parity_identical": parity.all_modes_identical,
            "final_state": pipeline.get_state(),
        }
    finally:
        pipeline.close()


def run_bench_command(items: int = 300, batches: int = 15, seed: int = 42) -> dict[str, object]:
    """Execute bounded-memory benchmark and return serializable telemetry."""
    bench = HydroReplayBenchmarker()
    report = bench.run_memory_benchmark(items=items, batches=batches, seed=seed)
    window = bench.run_window_eval_benchmark(items=items, batches=batches, seed=seed)
    return {"command": "bench", **report.to_dict(), "window_eval": window.to_dict()}


def run_fault_replay_command(seed: int = 77) -> dict[str, object]:
    """Execute full six-mode parity and rollback/fencing fault replay."""
    bench = HydroReplayBenchmarker()
    samples = bench.generate_synthetic_bed_samples(count=16, seed=seed)
    report = bench.run_fault_replay(samples)
    return {"command": "fault-replay", **report.to_dict()}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo_command(db_path=args.db_path, seed=args.seed)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        payload = run_bench_command(items=args.items, batches=args.batches, seed=args.seed)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        payload = run_fault_replay_command(seed=args.seed)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["all_passed"] else 1

    if args.command == "serve":
        base_cfg = PipelineConfig.from_json_file()
        cfg = PipelineConfig(
            cutoff_cycle_hour=base_cfg.cutoff_cycle_hour,
            num_shards=base_cfg.num_shards,
            quantize_decimals=base_cfg.quantize_decimals,
            base_learning_rate=base_cfg.base_learning_rate,
            cycle_decay_rate=base_cfg.cycle_decay_rate,
            l2_regularization=base_cfg.l2_regularization,
            max_grad_norm=base_cfg.max_grad_norm,
            second_moment_beta=base_cfg.second_moment_beta,
            damping_epsilon=base_cfg.damping_epsilon,
            drift_alert_threshold=base_cfg.drift_alert_threshold,
            quarantine_z_threshold=base_cfg.quarantine_z_threshold,
            coking_temp_baseline_c=base_cfg.coking_temp_baseline_c,
            coking_pressure_baseline_mpa=base_cfg.coking_pressure_baseline_mpa,
            db_path=args.db_path,
        )
        pipeline = HydroDenitroPipeline(cfg)
        dispatcher = HydroApiDispatcher(pipeline=pipeline)
        server = create_http_server(host=args.host, port=args.port, dispatcher=dispatcher)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
