"""Replaying saved durations never depends on the collector's current clock."""

import unittest

from invarlock.workflows.contracts import digest
from invarlock.workflows.sessions import Session


class RecordedDeadline(unittest.TestCase):
    def test_completed_turn_boundary(self):
        messages = [{"role": "user", "content": "q"}]
        rendered = history = digest(messages)
        for continuous, elapsed, stop in (
            (False, 999, "answer"),
            (False, 1000, "answer"),
            (False, 1001, "timeout"),
            (True, 999, "answer"),
            (True, 1000, "timeout"),
            (True, 1001, "timeout"),
        ):
            with self.subTest(continuous=continuous, elapsed=elapsed):
                model = {
                    "provider": "vllm_offline",
                    "settings": {"scheduler": "continuous-v1"} if continuous else {},
                    "output": 8,
                    "context": 32,
                }
                reply = {
                    "rendered": rendered,
                    "input_tokens": 8,
                    "output_tokens": 1,
                    "finish": "stop",
                    "elapsed_ms": elapsed,
                    "text": "done",
                }
                if continuous:
                    scope = digest(["subject", "q"])
                    reply["request_id"] = digest([scope, 0, history, rendered])
                # Pin the original outcome independently of Session.apply.
                saved = {
                    "id": "q",
                    "events": [{"turn": 0, "history": history, "reply": reply}],
                    "state": {},
                    "stop": stop,
                    "answer": "done" if stop == "answer" else None,
                    "writes": [],
                    "invalid": False,
                }
                session = Session(
                    "q",
                    {"initial": {}, "tools": {}},
                    messages,
                    {"bytes": 256, "generated": 8, "seconds": 1},
                    model,
                    role="subject",
                )
                session.replay(saved)
                self.assertEqual(session.stop, stop)
                self.assertEqual(session.elapsed, elapsed)
