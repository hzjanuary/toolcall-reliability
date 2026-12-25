"""Strict, finite JSON protocol and explicit schema subset; never executes tools."""
from __future__ import annotations
import json
from collections import defaultdict
from math import isfinite

def _pairs(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError("duplicate JSON key")
        out[k] = v
    return out

def parse_prediction(raw):
    if type(raw) is str:
        try:
            raw = json.loads(raw, object_pairs_hook=_pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-finite")))
        except (ValueError, TypeError, RecursionError):
            return None
    if type(raw) is not dict or set(raw) != {"tool", "arguments"}:
        return None
    if raw["tool"] is not None and (type(raw["tool"]) is not str or not raw["tool"]):
        return None
    if type(raw["arguments"]) is not dict:
        return None
    return raw

def schema_ok(arguments, schema):
    if type(arguments) is not dict or schema["type"] != "object":
        return False
    props = schema["properties"]
    if any(key not in arguments for key in schema.get("required", [])):
        return False
    if schema.get("additionalProperties") is False and set(arguments) - set(props):
        return False
    for k, v in arguments.items():
        if k not in props:
            continue
        spec = props[k]
        typ = {"string": str, "integer": int, "boolean": bool, "number": (int, float)}[spec["type"]]
        # bool must not pass Python's isinstance(int).
        if isinstance(typ, tuple):
            if type(v) not in typ or not isfinite(v):
                return False
        elif type(v) is not typ:
            return False
        if "minimum" in spec and v < spec["minimum"]:
            return False
        if "maximum" in spec and v > spec["maximum"]:
            return False
        if "enum" in spec and v not in spec["enum"]:
            return False
    return True

def score(case, raw):
    pred = parse_prediction(raw)
    target = case["expected"]
    wants_call = target["tool"] is not None
    if pred is None:
        return {"exact": False, "parsed": False, "schema_valid": False, "called": False,
                "correct_tool": False, "false_call": False, "missed_call": wants_call, "wants_call": wants_call, "protocol_valid": False}
    called = pred["tool"] is not None
    tool = next((t for t in case["tools"] if t["name"] == pred["tool"]), None)
    shape_ok = (tool is not None and schema_ok(pred["arguments"], tool["parameters"])) if called else not pred["arguments"]
    exact = shape_ok and pred == target
    return {"exact": exact, "parsed": True, "schema_valid": shape_ok if called else False,
            "called": called, "correct_tool": wants_call and pred["tool"] == target["tool"],
            "false_call": called and not wants_call, "missed_call": wants_call and not called,
            "wants_call": wants_call, "protocol_valid": shape_ok}

def summarize(rows):
    def ratio(n, d):
        return n / d if d else None
    return {
        "n": len(rows),
        "exact_accuracy": ratio(sum(r["exact"] for r in rows), len(rows)),
        "parse_rate": ratio(sum(r["parsed"] for r in rows), len(rows)),
        "protocol_valid_rate": ratio(sum(r["protocol_valid"] for r in rows), len(rows)),
        "call_schema_valid_rate": ratio(sum(r["schema_valid"] for r in rows), sum(r["called"] for r in rows)),
        "tool_accuracy_on_required_calls": ratio(sum(r["correct_tool"] for r in rows), sum(r["wants_call"] for r in rows)),
        "false_call_rate_on_abstain_cases": ratio(sum(r["false_call"] for r in rows), sum(not r["wants_call"] for r in rows)),
        "missed_call_rate_on_required_calls": ratio(sum(r["missed_call"] for r in rows), sum(r["wants_call"] for r in rows)),
        "exact_on_required_calls": ratio(sum(r["exact"] and r["wants_call"] for r in rows), sum(r["wants_call"] for r in rows)),
        "exact_on_abstain_cases": ratio(sum(r["exact"] and not r["wants_call"] for r in rows), sum(not r["wants_call"] for r in rows)),
    }

def report(rows, predictions):
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or set(predictions) != set(ids):
        raise ValueError("prediction IDs must exactly match dataset IDs")
    by_kind, by_family, scored = defaultdict(list), defaultdict(list), []
    for row in rows:
        s = score(row, predictions[row["id"]])
        by_kind[row["kind"]].append(s)
        by_family[row["family"]].append(s)
        scored.append(s)
    overall = summarize(scored)
    a, b = overall["exact_on_required_calls"], overall["exact_on_abstain_cases"]
    overall["balanced_exact"] = (a + b) / 2 if a is not None and b is not None else None
    return {"overall": overall, "by_kind": {k: summarize(v) for k, v in sorted(by_kind.items())},
            "by_family": {k: summarize(v) for k, v in sorted(by_family.items())}}
