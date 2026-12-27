"""The offline review remains usable if optional local inference fails."""
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from review import FIELDS, assess, ollama


CASE = {"case_id": "T", **{field: 1.0 for fields in FIELDS.values() for field in fields}}


class AgentAvailabilityTests(unittest.TestCase):
    def test_disconnected_server_preserves_manual_evidence(self):
        def unavailable(_messages):
            raise URLError("connection refused")

        result = assess(unavailable, CASE)
        self.assertEqual(result["status"], "agent_unavailable")
        self.assertEqual(set(result["evidence"]), set(FIELDS))
        self.assertEqual(result["trace"], [])
        self.assertNotIn("proposal", result)

    def test_timeout_after_evidence_preserves_trace(self):
        replies = iter([json.dumps({"tool": "morning"})])

        def timeout(_messages):
            try:
                return next(replies)
            except StopIteration:
                raise TimeoutError("timed out")

        result = assess(timeout, CASE)
        self.assertEqual(result["status"], "agent_unavailable")
        self.assertEqual(result["trace"][0]["tool"], "morning")
        self.assertEqual(set(result["evidence"]), set(FIELDS))
        self.assertNotIn("proposal", result)

    def test_invalid_server_envelope_falls_back(self):
        for payload in (b"not-json", b"{}", b'{"message":{"content":[]}}'):
            with self.subTest(payload=payload), patch("review.urlopen", return_value=io.BytesIO(payload)):
                result = assess(lambda messages: ollama("local-model", messages), CASE)
                self.assertEqual(result["status"], "agent_unavailable")
                self.assertNotIn("proposal", result)
