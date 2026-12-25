"""Optional pinned Qwen3 GPU inference; no training, network tools or API calls."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
import hashlib
import re
import statistics
import time
from pathlib import Path
from .dataset import make_dataset, manifest, fingerprint
from .evaluate import prompt
from .scoring import report

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def atomic_json(path, value):
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        if old != value:
            raise ValueError(f"Conflicting checkpoint: {path.name}")
        return
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("x") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temp, path)  # Never replace a completed record.
    except FileExistsError:
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Conflicting checkpoint: {path.name}")
    finally:
        temp.unlink()


def select_rows(split, limit=None):
    rows = [r for r in make_dataset() if r["split"] == split]
    if limit is not None:
        if split != "dev" or limit < 1 or limit > len(rows):
            raise ValueError("partial pilots are restricted to dev")
        rows = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())[:limit]
    return rows


def load_records(directory, rows, run_hash):
    records = {}
    directory = Path(directory)
    expected = {r["id"]: fingerprint(r) for r in rows}
    for path in sorted(directory.glob("case-*.json")):
        rec = json.loads(path.read_text())
        if rec.get("run_hash") != run_hash or rec.get("case_id") not in expected:
            raise ValueError("checkpoint is from a different run/selection")
        if rec.get("case_hash") != expected[rec["case_id"]]:
            raise ValueError("case fingerprint mismatch")
        if path.name != f"case-{rec['case_id']}.json" or rec["case_id"] in records:
            raise ValueError("duplicate or misnamed checkpoint case")
        if type(rec.get("response")) is not str:
            raise ValueError("invalid response record")
        records[rec["case_id"]] = rec
    return records


def p95(xs):
    return sorted(xs)[max(0, (95 * len(xs) + 99) // 100 - 1)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--local-files-only", action="store_true", help="Require cached weights; no downloads")
    args = p.parse_args(argv)
    if args.max_new_tokens < 32 or args.max_new_tokens > 512:
        p.error("max-new-tokens must be 32–512")
    rows = select_rows(args.split, args.limit)
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required; no silent CPU fallback")
    torch.manual_seed(20261225)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False,
                                                local_files_only=args.local_files_only, dtype=torch.float16,
                                                device_map={"": 0}, use_safetensors=True).eval()
    # Refuse a silent model revision or CPU dispatch.
    if getattr(model.config, "_commit_hash", None) not in (None, REVISION):
        raise RuntimeError("resolved model revision differs")
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("model is not fully on CUDA")
    base = Path(__file__).parent
    source_hash = fingerprint({f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(base.glob("*.py"))})
    config = {
        "model": MODEL, "revision": REVISION, "precision": "fp16", "split": args.split,
        "manifest": manifest(make_dataset()), "selection_sha256": fingerprint(rows),
        "source_sha256": source_hash, "seed": 20261225, "max_new_tokens": args.max_new_tokens,
        "generation": "greedy, no tools, JSON text only; no correction or retry",
        "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
        "transformers": importlib.metadata.version("transformers"),
        "accelerate": importlib.metadata.version("accelerate"),
        "gpu": torch.cuda.get_device_name(0), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.run_dir / "manifest.json", config)
    run_hash = fingerprint(config)
    records = load_records(args.run_dir, rows, run_hash)
    for case in rows:
        if case["id"] in records:
            continue
        inputs = tok.apply_chat_template([{"role": "user", "content": prompt(case)}],
                                         tokenize=True, add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True).to("cuda:0")
        n = inputs["input_ids"].shape[1]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - before
        response = tok.decode(output[0, n:], skip_special_tokens=True)
        rec = {"case_id": case["id"], "case_hash": fingerprint(case), "run_hash": run_hash,
               "response": response, "input_tokens": n, "output_tokens": output.shape[1]-n,
               "latency_seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        atomic_json(args.run_dir / f"case-{case['id']}.json", rec)
        records[case["id"]] = rec
        print(f"Completed {len(records)}/{len(rows)}", flush=True)
    # Complete selected cohort only, never cherry-pick finished predictions.
    assert len(records) == len(rows)
    metrics = report(rows, {k: v["response"] for k, v in records.items()})
    durations = [v["latency_seconds"] for v in records.values()]
    peak = max(v["peak_allocated_bytes"] for v in records.values())
    result = {
        "config": config, "run_hash": run_hash, "n": len(rows), "partial_dev_pilot": args.limit is not None,
        "metrics": metrics, "generation_latency_median_seconds": statistics.median(durations),
        "generation_latency_p95_seconds": p95(durations), "peak_allocated_bytes": peak,
        "latency_scope": "generation only incl. synchronized CUDA; first call may be cold; excludes tokenization and download",
        "model_inference_performed": True,
    }
    atomic_json(args.run_dir / "summary.json", result)
    print(json.dumps(result, indent=2))
if __name__ == "__main__":
    main()
