"""Standard-library ThreadingHTTPServer and direct-dispatch HTTP API layer."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .bed_ckpt_ledger import (
    BatchKeyConflictError,
    GenerationConflictError,
    RetractionConflictError,
    RollbackTargetError,
)
from .catalyst_bed_slice import TelemetryValidationError
from .coking_drift_gate import DriftGateGenerationError
from .denitro_scale_norm import ScalerGenerationError
from .hydro_grad_accum import GradGenerationError
from .hydro_replay_bench import HydroReplayBenchmarker
from .pipeline import HydroDenitroPipeline, PipelineConfig
from .reactor_shard_fold import ShardFoldError
from .train_eval_window import TrainWindowError

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL ledger check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/beds/commit", "summary": "Commit catalyst bed telemetry batch"},
    {"method": "GET", "path": "/api/v1/beds/state", "summary": "Inspect active generation and weights"},
    {"method": "GET", "path": "/api/v1/beds/eval", "summary": "Deterministic per-train denitrogenation evaluation"},
    {"method": "POST", "path": "/api/v1/beds/rollback", "summary": "Roll back to prior catalyst generation"},
    {"method": "POST", "path": "/api/v1/beds/parity", "summary": "Run six-mode numerical parity audit"},
)


class HydroApiDispatcher:
    """Pure-Python HTTP route dispatcher callable directly in tests or via HTTPServer."""

    def __init__(
        self,
        pipeline: HydroDenitroPipeline | None = None,
        benchmarker: HydroReplayBenchmarker | None = None,
    ) -> None:
        self._pipeline = pipeline or HydroDenitroPipeline(PipelineConfig.from_json_file())
        self._benchmarker = benchmarker or HydroReplayBenchmarker()

    @property
    def pipeline(self) -> HydroDenitroPipeline:
        """Return managed HydroDenitroPipeline instance."""
        return self._pipeline

    def _parse_json_body(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes or not body_bytes.strip():
            return {}
        try:
            decoded = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON request body must be an object")
        return decoded

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, object]]:
        """Dispatch an HTTP request and return (status_code, response_dict)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()
        try:
            if path == "/healthz":
                if verb != "GET":
                    return 405, {"error": "method_not_allowed", "detail": "Use GET /healthz"}
                state = self._pipeline.get_state()
                return 200, {
                    "status": "ok",
                    "service": "coaltar_hydro_denitro",
                    "generation_id": state["generation_id"],
                    "journal_mode": state["journal_mode"],
                }

            if path == "/routes":
                if verb != "GET":
                    return 405, {"error": "method_not_allowed", "detail": "Use GET /routes"}
                return 200, {"routes": list(ROUTE_TABLE)}

            if path == "/api/v1/beds/state":
                if verb != "GET":
                    return 405, {"error": "method_not_allowed", "detail": "Use GET /api/v1/beds/state"}
                return 200, self._pipeline.get_state()

            if path == "/api/v1/beds/eval":
                if verb != "GET":
                    return 405, {"error": "method_not_allowed", "detail": "Use GET /api/v1/beds/eval"}
                return 200, self._pipeline.get_evaluation()

            if path == "/api/v1/beds/commit":
                if verb != "POST":
                    return 405, {"error": "method_not_allowed", "detail": "Use POST /api/v1/beds/commit"}
                payload = self._parse_json_body(body_bytes)
                batch_key = str(payload.get("batch_key", "")).strip()
                records = payload.get("records")
                if not isinstance(records, list):
                    raise ValueError("'records' must be a JSON array")
                exp_gen = payload.get("expected_generation")
                expected_generation = None if exp_gen is None else int(exp_gen)
                cutoff = payload.get("cutoff_cycle_hour")
                cutoff_val = None if cutoff is None else float(cutoff)
                result = self._pipeline.commit_batch(
                    batch_key=batch_key,
                    raw_records=records,
                    expected_generation=expected_generation,
                    cutoff_cycle_hour=cutoff_val,
                )
                return 200, result

            if path == "/api/v1/beds/rollback":
                if verb != "POST":
                    return 405, {"error": "method_not_allowed", "detail": "Use POST /api/v1/beds/rollback"}
                payload = self._parse_json_body(body_bytes)
                if "target_generation" not in payload:
                    raise ValueError("'target_generation' is required")
                target_gen = int(payload["target_generation"])
                exp_gen = payload.get("expected_generation")
                expected_generation = None if exp_gen is None else int(exp_gen)
                result = self._pipeline.rollback_to_generation(
                    target_generation=target_gen,
                    expected_generation=expected_generation,
                )
                return 200, result

            if path == "/api/v1/beds/parity":
                if verb != "POST":
                    return 405, {"error": "method_not_allowed", "detail": "Use POST /api/v1/beds/parity"}
                payload = self._parse_json_body(body_bytes)
                batch_size = int(payload.get("batch_size", 3))
                num_shards = int(payload.get("num_shards", 4))
                seed = int(payload.get("seed", 2026))
                raw_records = payload.get("records")
                samples = None
                if raw_records is not None:
                    if not isinstance(raw_records, list):
                        raise ValueError("'records' must be a JSON array when provided")
                    slicer = self._benchmarker._slicer
                    samples = tuple(slicer.parse_sample(item) for item in raw_records)
                report = self._benchmarker.run_six_mode_parity(
                    samples=samples,
                    batch_size=batch_size,
                    num_shards=num_shards,
                    seed=seed,
                )
                return 200, report.to_dict()

            return 404, {"error": "not_found", "detail": f"Unknown path: {path}"}

        except RollbackTargetError as exc:
            return 404, {"error": "rollback_target_not_found", "detail": str(exc)}
        except (
            GenerationConflictError,
            BatchKeyConflictError,
            RetractionConflictError,
            ShardFoldError,
            ScalerGenerationError,
            GradGenerationError,
            DriftGateGenerationError,
            TrainWindowError,
        ) as exc:
            return 409, {"error": "conflict", "detail": str(exc)}
        except (ValueError, TypeError, TelemetryValidationError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    dispatcher: HydroApiDispatcher | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer wired to HydroApiDispatcher."""
    api = dispatcher or HydroApiDispatcher()

    class _HydroRequestHandler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            content_length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_length) if content_length > 0 else b""
            status, payload = api.dispatch(self.command, self.path, body)
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle()

        def do_POST(self) -> None:  # noqa: N802
            self._handle()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _HydroRequestHandler)
    server.daemon_threads = True
    return server
