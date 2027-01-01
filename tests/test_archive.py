"""Offline archive verification; the historical measurements are never rewritten."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from toolcall.verify_archive import verify_archive

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "qwen-dev24"


class ArchiveTest(unittest.TestCase):
    def test_published_archive(self):
        result = verify_archive(ARCHIVE, "dev", 24)
        self.assertEqual(result["n"], 24)
        self.assertEqual(result["metrics"]["overall"]["exact_accuracy"], 16 / 24)
        self.assertEqual(result["metrics"]["overall"]["false_call_rate_on_abstain_cases"], 7 / 16)
        self.assertEqual(result["generation_latency_median_seconds"], 1.4923905735000176)
        self.assertEqual(result["generation_latency_p95_seconds"], 2.007479607999926)
        self.assertEqual(result["peak_allocated_bytes"], 8137941504)

    def test_wrong_selection(self):
        with self.assertRaisesRegex(ValueError, "selection_sha256"):
            verify_archive(ARCHIVE, "dev", 23)

    def mutate(self, relative, change, error):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "run"
            shutil.copytree(ARCHIVE, dest)
            path = dest / relative
            obj = json.loads(path.read_text())
            change(obj)
            path.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, error):
                verify_archive(dest, "dev", 24)

    def test_cached_metrics_recomputed(self):
        self.mutate("summary.json", lambda s: s["metrics"]["overall"].update(exact_accuracy=1.0),
                    "Summary mismatch: metrics")

    def test_timing_aggregate_recomputed(self):
        self.mutate("summary.json", lambda s: s.update(generation_latency_p95_seconds=0.0),
                    "Summary mismatch: generation_latency_p95_seconds")

    def test_record_provenance(self):
        self.mutate("case-dev-calendar-0-2-unavailable.json", lambda s: s.update(case_hash="wrong"),
                    "Case provenance mismatch")

    def test_invalid_token_and_latency_metadata(self):
        record = "case-dev-calendar-0-2-unavailable.json"
        for update, error in [
            ({"input_tokens": True}, "Invalid input token"),
            ({"output_tokens": 161}, "Invalid output token"),
            ({"latency_seconds": -0.1}, "Invalid generation latency"),
            ({"peak_allocated_bytes": 10**20}, "Invalid allocated memory"),
            ({"latency_seconds": float("inf")}, "Non-finite JSON constant"),
        ]:
            with self.subTest(update=update):
                self.mutate(record, lambda s: s.update(update), error)

    def test_missing_extra_and_duplicate_json(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "run"
            shutil.copytree(ARCHIVE, dest)
            record = "case-dev-calendar-0-2-unavailable.json"
            path = dest / record
            original = path.read_text()
            path.unlink()
            with self.assertRaisesRegex(ValueError, "exactly match"):
                verify_archive(dest, "dev", 24)
            path.write_text(original)
            extra = dest / "case-extra.json"
            extra.write_text(original)
            with self.assertRaisesRegex(ValueError, "exactly match"):
                verify_archive(dest, "dev", 24)
            extra.unlink()
            path.write_text(original.replace('"case_id":', '"case_id":"other","case_id":', 1))
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                verify_archive(dest, "dev", 24)

    def test_nonfinite_overflow_and_bool_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "run"
            shutil.copytree(ARCHIVE, dest)
            path = dest / "summary.json"
            original = path.read_text()
            path.write_text(original.replace("1.4923905735000176", "1e999", 1))
            with self.assertRaisesRegex(ValueError, "Non-finite JSON number"):
                verify_archive(dest, "dev", 24)
            path.write_text(original.replace('"model_inference_performed": true', '"model_inference_performed": 1'))
            with self.assertRaisesRegex(ValueError, "Summary mismatch: model_inference_performed"):
                verify_archive(dest, "dev", 24)
