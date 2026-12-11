"""Unit tests for HTTP direct dispatch, ephemeral-port smoke test, and CLI commands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from coaltar_hydro_denitro.cli import main as cli_main
from coaltar_hydro_denitro.http_api import HydroApiDispatcher, create_http_server
from coaltar_hydro_denitro.hydro_replay_bench import HydroReplayBenchmarker
from coaltar_hydro_denitro.pipeline import HydroDenitroPipeline, PipelineConfig


class TestApiAndCli(unittest.TestCase):
    """Verify HTTP API direct dispatch, live ephemeral-port smoke test, and CLI commands."""

    def setUp(self) -> None:
        self.bench = HydroReplayBenchmarker()
        self.samples = self.bench.generate_synthetic_bed_samples(count=12, seed=21)
        self.pipeline = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        self.dispatcher = HydroApiDispatcher(pipeline=self.pipeline, benchmarker=self.bench)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_direct_healthz_routes_and_initial_state(self) -> None:
        status_h, health = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(health["status"], "ok")

        status_r, routes = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/beds/commit", paths)
        self.assertIn("/api/v1/beds/rollback", paths)
        self.assertIn("/api/v1/beds/parity", paths)

        status_s, state = self.dispatcher.dispatch("GET", "/api/v1/beds/state")
        self.assertEqual(status_s, 200)
        self.assertEqual(state["generation_id"], 0)

    def test_direct_commit_replay_conflict_and_rollback_cycle(self) -> None:
        body1 = json.dumps(
            {
                "batch_key": "api-batch-1",
                "expected_generation": 0,
                "records": [s.to_dict() for s in self.samples[:6]],
            }
        ).encode("utf-8")
        st1, res1 = self.dispatcher.dispatch("POST", "/api/v1/beds/commit", body1)
        self.assertEqual(st1, 200)
        self.assertEqual(res1["generation_id"], 1)
        self.assertFalse(res1["replayed"])

        # Idempotent replay
        st_rep, res_rep = self.dispatcher.dispatch("POST", "/api/v1/beds/commit", body1)
        self.assertEqual(st_rep, 200)
        self.assertTrue(res_rep["replayed"])

        # Conflict on same key with modified records
        bad_body = json.dumps(
            {
                "batch_key": "api-batch-1",
                "expected_generation": 1,
                "records": [s.to_dict() for s in self.samples[6:9]],
            }
        ).encode("utf-8")
        st_conf, _ = self.dispatcher.dispatch("POST", "/api/v1/beds/commit", bad_body)
        self.assertEqual(st_conf, 409)

        # Stage partial batch then rollback to generation 0
        self.pipeline.stage_uncommitted_micro_batch(self.samples[6:9], expected_generation=1)
        rb_body = json.dumps({"target_generation": 0, "expected_generation": 1}).encode("utf-8")
        st_rb, res_rb = self.dispatcher.dispatch("POST", "/api/v1/beds/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertEqual(res_rb["generation_id"], 2)
        self.assertEqual(res_rb["staged_buffer_count"], 0)

    def test_direct_parity_and_error_status_codes(self) -> None:
        parity_body = json.dumps({"batch_size": 3, "num_shards": 4, "seed": 21}).encode("utf-8")
        st_p, res_p = self.dispatcher.dispatch("POST", "/api/v1/beds/parity", parity_body)
        self.assertEqual(st_p, 200)
        self.assertTrue(res_p["all_modes_identical"])

        st_404, _ = self.dispatcher.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(st_404, 404)
        st_405, _ = self.dispatcher.dispatch("POST", "/healthz")
        self.assertEqual(st_405, 405)
        st_400, _ = self.dispatcher.dispatch("POST", "/api/v1/beds/commit", b"{not-json")
        self.assertEqual(st_400, 400)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, dispatcher=self.dispatcher)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_command_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo", "--seed", "17"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertTrue(data["six_mode_parity_identical"])
        self.assertEqual(data["staged_after_rollback"], 0)

    def test_cli_bench_command_outputs_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--items", "60", "--batches", "6"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertEqual(data["items"], 60)
        self.assertGreater(data["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_command_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["fault-replay", "--seed", "77"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "fault-replay")
        self.assertTrue(data["all_passed"])


if __name__ == "__main__":
    unittest.main()
