"""Loopback service and capture inputs."""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/hosted-service/capture.py"


def module():
    spec = importlib.util.spec_from_file_location("hosted_capture", SCRIPT)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def response(content="yes", model="simulation-model"):
    return {
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"completion_tokens": 1},
    }


@contextmanager
def server(responses):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(
                {
                    "body": json.loads(
                        self.rfile.read(int(self.headers["Content-Length"]))
                    ),
                    "authorization": self.headers.get("Authorization"),
                }
            )
            item = responses[min(len(requests) - 1, len(responses) - 1)]
            if isinstance(item, float):
                time.sleep(item)
                return
            status, body = item
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=httpd.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions", requests
    finally:
        httpd.shutdown()
        worker.join()
        httpd.server_close()


def protocol(helper, url, count=2):
    service = {
        "provider": "local-http-simulation",
        "service": "chat",
        "deployment": "test",
        "endpoint": url,
        "model": "simulation-model",
        "expected_observed_model": "simulation-model",
        "exposed_revision": None,
    }
    return {
        "format": helper.FORMAT,
        "services": {
            "baseline": service,
            "subject": {**service, "deployment": "test-second-window"},
        },
        "environment": {"purpose": "HTTP simulation fixture"},
        "journey_source_digest": helper.digest(
            SCRIPT.with_name("journey.py").read_bytes()
        ),
        "collector_source_digest": helper.digest(SCRIPT.read_bytes()),
        "harness": {
            "name": "http-simulation-fixture",
            "version": "1",
            "source_digest": helper.digest(Path(__file__).read_bytes()),
        },
        "configuration": {
            "temperature": 0,
            "system_prompt": "Reply yes",
            "max_tokens": 8,
        },
        "limits": {
            "max_calls": count,
            "max_total_output_tokens": count * 8,
            "timeout_seconds": 2,
            "max_wall_seconds": 10,
            "max_response_bytes": 4096,
        },
        "cases": [
            {
                "id": f"case-{i}",
                "input": "Is this a simulation fixture?",
                "expected": "yes",
            }
            for i in range(count)
        ],
        "policy": {
            "format": "invarlock/comparison-policy-v1",
            "slices": [],
            "metrics": [
                {
                    "name": "quality",
                    "kind": "exact_match",
                    "configuration": {},
                    "direction": "higher",
                    "unit": "score",
                    "aggregation": "mean",
                    "minimum_count": count,
                    "maximum_regression": 0.7,
                    "maximum_interval_width": 2,
                    "subject_minimum": 0.1,
                }
            ],
        },
    }


def collect_fixture(tmp_path, helper, declaration, role="baseline", suffix=""):
    path = tmp_path / f"protocol{suffix}.json"
    pin = helper.write(path, declaration)
    destination = tmp_path / f"{role}{suffix}"
    capture_pin = helper.collect(path, pin, role, destination)
    return path, pin, destination / "capture.json", capture_pin
