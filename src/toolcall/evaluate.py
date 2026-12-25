"""Synthetic baselines, evaluation CLI, and explicitly local model prompts."""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from .dataset import make_dataset, manifest, canonical, public_case, fingerprint
from .scoring import report, schema_ok

ABSTAIN = {"tool": None, "arguments": {}}
STOP = set("a an the for of please to in on at with from is sample specified system".split())

def words(s):
    return set(re.findall(r"[a-z]+", s.lower())) - STOP

def lexical(case, margin=0, threshold=0.25, force=False):
    q = case["question"]
    query = words(q)
    ranked = []
    for t in case["tools"]:
        tokens = words(t["description"]) | words(t["name"])
        score = len(query & tokens) / max(1, len(tokens))
        ranked.append((score, t["name"], t))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    if not ranked or (not force and (ranked[0][0] < threshold or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < margin))):
        return ABSTAIN.copy()
    fn = ranked[0][2]
    params = fn["parameters"]
    args = {}
    for key, spec in params["properties"].items():
        pat = r"(?i)(?<!\w)" + re.escape(key) + r'\s*(?:=|:)?\s*"?([\w-]+)'
        hit = re.search(pat, q)
        val = hit.group(1) if hit else None
        if val is None:
            fallback = { "string": r'identifier\s+([\w-]+)', "integer": r'parameter\s+(\d+)', "boolean": r'(with|without)\s+details'}[spec["type"]]
            hit = re.search(fallback, q, re.I)
            val = hit.group(1) if hit else None
        if key == "include_details" and val is None:
            hit = re.search(r"details\s+(on|off)", q, re.I)
            val = hit.group(1) if hit else None
        if val is None:
            continue
        if spec["type"] == "integer":
            if not val.isdigit():
                continue
            val = int(val)
        elif spec["type"] == "boolean":
            if val.lower() not in ("true", "false", "yes", "no", "on", "off", "with", "without"):
                continue
            val = val.lower() in ("true", "yes", "on", "with")
        args[key] = val
    if not force and not schema_ok(args, params):
        return ABSTAIN.copy()
    return {"tool": fn["name"], "arguments": args}

def baseline(rows, **kw):
    return {r["id"]: lexical(public_case(r), **kw) for r in rows}

def tune(rows):
    # Prespecified grid; dev families only. Balanced accuracy avoids majority abstention.
    candidates = []
    for threshold in (.1, .2, .3, .4, .5):
        for margin in (0, .05, .1, .15):
            m = report(rows, baseline(rows, threshold=threshold, margin=margin))["overall"]
            candidates.append((m["balanced_exact"], -m["false_call_rate_on_abstain_cases"], threshold, margin))
    best = max(candidates)
    return {"threshold": best[2], "margin": best[3], "dev_balanced_exact": best[0]}

def prompt(case):
    return (
        "You are evaluating mock functions only. Do not call any actual tool. "
        "Return exactly one JSON object, no prose or markdown: "
        '{"tool":"name","arguments":{"key":value}} or {"tool":null,"arguments":{}}. '
        "Choose an available tool only if it meets the request and all required parameters are given. "
        "Never guess missing parameters; abstain from unavailable, irrelevant, or underspecified calls.\n"
        "Available tools:\n" + canonical(case["tools"]) + "\nRequest:\n" + case["question"]
    )

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/pilot.json")
    p.add_argument("--predictions", type=Path, help="JSON file {case_id: response-string/object}; evaluated on test only")
    p.add_argument("--export-prompts", type=Path)
    args = p.parse_args(argv)
    examples = make_dataset()
    dev = [r for r in examples if r["split"] == "dev"]
    test = [r for r in examples if r["split"] == "test"]
    if args.export_prompts:
        args.export_prompts.write_text(json.dumps([{"id": r["id"], "prompt": prompt(public_case(r))} for r in test], indent=2)+"\n")
    config = tune(dev)
    results = {"manifest": manifest(examples), "pilot_only": True, "model_inference_performed": False,
               "tuning": {"split":"dev", **config}, "baselines": {
                   "always_abstain": report(test, {x["id"]: ABSTAIN for x in test}),
                   "forced_lexical": report(test, baseline(test, force=True)),
                   "selective_lexical": report(test, baseline(test, threshold=config["threshold"], margin=config["margin"])),
               }}
    if args.predictions:
        payload = json.loads(args.predictions.read_text())
        results["external_predictions"] = {"sha256": fingerprint(payload), "metrics": report(test, payload),
                                            "provenance": "caller-supplied, not independently verified"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True)+"\n")
    print(json.dumps({"manifest": results["manifest"], "tuning": results["tuning"],
                     "test": {k:v["overall"] for k,v in results["baselines"].items()}}, indent=2))
if __name__ == "__main__":
    main()
