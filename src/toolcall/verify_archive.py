"""Read-only offline consistency check for a complete v1 GPU run archive."""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from .dataset import canonical, fingerprint, make_dataset, manifest
from .infer import MODEL, REVISION, p95, select_rows
from .scoring import report

LATENCY_SCOPE = (
    "generation only incl. synchronized CUDA; first call may be cold; "
    "excludes tokenization and download"
)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _read_json(path):
    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_pairs,
        parse_float=_finite_float,
        parse_constant=_reject_constant,
    )
    if type(value) is not dict:
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _int_in(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def verify_archive(directory, split, limit=None):
    """Recompute a complete caller-selected cohort; never load model weights.

    Consistency is not authentication: the manifest records source/model/runtime
    metadata rather than proving what hardware or source produced the responses.
    """
    _require(split in ("dev", "test"), "Expected dev or test split")
    rows = select_rows(split, limit)
    directory = Path(directory)
    config = _read_json(directory / "manifest.json")
    for key, expected in {
        "model": MODEL,
        "revision": REVISION,
        "precision": "fp16",
        "split": split,
        "seed": 20261225,
        "generation": "greedy, no tools, JSON text only; no correction or retry",
        "manifest": manifest(make_dataset()),
        "selection_sha256": fingerprint(rows),
    }.items():
        _require(canonical(config.get(key)) == canonical(expected), f"Manifest mismatch: {key}")
    max_tokens = config.get("max_new_tokens")
    _require(_int_in(max_tokens, 32, 512), "Invalid generation token cap")
    _require(
        type(config.get("source_sha256")) is str
        and re.fullmatch(r"[0-9a-f]{64}", config["source_sha256"]) is not None,
        "Invalid recorded source hash",
    )
    for key in ("accelerate", "cuda", "gpu", "torch", "transformers"):
        _require(type(config.get(key)) is str and bool(config[key]), f"Invalid runtime metadata: {key}")
    gpu_total = config.get("gpu_total_bytes")
    _require(type(gpu_total) is int and gpu_total > 0, "Invalid GPU capacity")
    run_hash = fingerprint(config)
    expected_files = {f"case-{row['id']}.json" for row in rows}
    actual_files = {p.name for p in directory.glob("case-*.json")}
    _require(expected_files == actual_files, "Case files must exactly match the selected cohort")
    responses, durations, peaks = {}, [], []
    for row in rows:
        case_id = row["id"]
        rec = _read_json(directory / f"case-{case_id}.json")
        _require(
            rec.get("case_id") == case_id
            and rec.get("case_hash") == fingerprint(row)
            and rec.get("run_hash") == run_hash,
            f"Case provenance mismatch: {case_id}",
        )
        _require(type(rec.get("response")) is str, f"Invalid raw response: {case_id}")
        _require(type(rec.get("input_tokens")) is int and rec["input_tokens"] > 0,
                 f"Invalid input token count: {case_id}")
        _require(_int_in(rec.get("output_tokens"), 0, max_tokens), f"Invalid output token count: {case_id}")
        elapsed = rec.get("latency_seconds")
        _require(type(elapsed) is float and elapsed > 0, f"Invalid generation latency: {case_id}")
        _require(_int_in(rec.get("peak_allocated_bytes"), 1, gpu_total),
                 f"Invalid allocated memory: {case_id}")
        responses[case_id] = rec["response"]
        durations.append(elapsed)
        peaks.append(rec["peak_allocated_bytes"])

    expected = {
        "config": config,
        "run_hash": run_hash,
        "n": len(rows),
        "partial_dev_pilot": limit is not None,
        "metrics": report(rows, responses),
        "generation_latency_median_seconds": statistics.median(durations),
        "generation_latency_p95_seconds": p95(durations),
        "peak_allocated_bytes": max(peaks),
        "latency_scope": LATENCY_SCOPE,
        "model_inference_performed": True,
    }
    saved = _read_json(directory / "summary.json")
    # Canonical comparison distinguishes JSON booleans from integers.
    for key in expected:
        _require(key in saved and canonical(saved[key]) == canonical(expected[key]), f"Summary mismatch: {key}")
    _require(set(saved) == set(expected), "Unexpected summary fields")
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--limit", type=int, help="Exact original development limit, if used")
    args = parser.parse_args(argv)
    try:
        result = verify_archive(args.run_dir, args.split, args.limit)
    except (ValueError, OSError, RecursionError) as error:
        parser.exit(1, f"Archive verification failed: {error}\n")
    print(f"Verified {result['n']} complete records, metrics and timing aggregates.")
    print("Internal consistency only; no model inference or runtime authentication performed.")


if __name__ == "__main__":
    main()
