"""A retained reference cannot refill a draining or retired backend."""

import unittest

from invarlock.runtime_providers.vllm_offline import OfflineEngine
from invarlock.runtime_providers.vllm_steps import Stepper
from invarlock.workflows.contracts import digest


def job(index):
    return {"id": digest(index), "scope": digest(["scope", index]), "tokens": [1, 2]}


class Fake:
    def __init__(self):
        self.active = set()
        self.fail_after = None
        self.callback = None

    def add_request(self, key, prompt, sampling):
        self.active.add(key)

    def step(self):
        return []

    def has_unfinished_requests(self):
        return bool(self.active)

    def abort_request(self, keys):
        if self.callback:
            self.callback()
        if self.fail_after is not None:
            self.active.difference_update(keys[: self.fail_after])
            self.fail_after = None
            raise OSError("lost abort acknowledgement")
        if not set(keys) <= self.active:
            raise KeyError("already released")
        self.active.difference_update(keys)


def runner(engine):
    return Stepper(
        engine,
        {
            "settings": {"cache": False},
            "batch_size": 4,
            "batch_tokens": 64,
            "context": 16,
            "output": 8,
        },
        None,
    )


class RetirementTest(unittest.TestCase):
    def test_partial_shutdown_allows_cleanup_only(self):
        for accepted in (0, 1, 2):
            with self.subTest(released=accepted):
                engine = Fake()
                stepper = runner(engine)
                stepper.tick([job(0), job(1)], [])
                engine.fail_after = accepted
                with self.assertRaises(OSError):
                    stepper.close()
                self.assertEqual(len(engine.active), 2 - accepted)
                with self.assertRaises(ValueError):
                    stepper.tick([job(2)], [])
                self.assertEqual(len(engine.active), 2 - accepted)
                stepper.close()
                self.assertFalse(engine.active)
                self.assertFalse(stepper.live)
                self.assertEqual(stepper._prompt_tokens, 0)

    def test_retained_reference_during_shutdown(self):
        engine = Fake()
        owner = object.__new__(OfflineEngine)
        old = owner.stepper = runner(engine)
        old.tick([job(0), job(1)], [])
        engine.fail_after = 1
        with self.assertRaises(OSError):
            old.tick([], [job(0)["id"]])
        with self.assertRaises(ValueError):
            old.tick([job(2)], [])
        calls = []

        def nested():
            with self.assertRaisesRegex(ValueError, "reentrant"):
                old.tick([], [])

        def shutdown():
            calls.append(True)
            with self.assertRaises(ValueError):
                old.tick([job(2)], [])

        engine.callback = nested
        owner._shutdown = shutdown
        owner.close()
        owner.close()
        self.assertEqual(calls, [True])
        self.assertIsNone(owner.stepper)
        self.assertFalse(engine.active)
        self.assertFalse(old.live)
        self.assertEqual(old._prompt_tokens, 0)
