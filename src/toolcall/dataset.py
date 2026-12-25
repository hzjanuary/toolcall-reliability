"""Original synthetic scenarios. No actual tools, services, or user data."""
from __future__ import annotations
import hashlib
import json
import random

# Each tuple: family, object noun, operation A/B, independent paraphrases, key1/2.
# Whole tool families are assigned to exactly one split; no BFCL examples used.
FAMILIES = [
    ("catalog", "catalog item", ("inspect", "look up", "show me"), ("compare", "contrast", "check differences"), "sku", "quantity"),
    ("library", "book record", ("find", "locate", "look up"), ("summarize", "outline", "give a digest of"), "isbn_code", "chapter"),
    ("metrics", "metric series", ("average", "mean", "typical level of"), ("maximum", "peak", "highest reading in"), "series_id", "window"),
    ("documents", "document sample", ("extract", "retrieve", "pull out"), ("count", "tally", "number of tokens in"), "doc_id", "page"),
    ("geometry", "shape sample", ("measure", "size", "determine dimensions of"), ("classify", "categorize", "identify type of"), "shape_id", "precision"),
    ("weather", "mock weather station", ("inspect", "read", "get the observation from"), ("compare", "contrast", "report differences at"), "station_id", "offset"),
    ("calendar", "fictional calendar", ("list", "show", "enumerate events in"), ("count", "tally", "how many events in"), "calendar_id", "days"),
    ("transit", "fictional transit line", ("estimate", "forecast", "predict the travel time for"), ("inspect", "view", "look up"), "route_id", "stops"),
    ("inventory", "simulated stock bin", ("count", "tally", "how many units in"), ("compare", "contrast", "check differences in"), "bin_id", "threshold"),
    ("audio", "generated audio sample", ("measure", "calculate", "find the average level of"), ("classify", "categorize", "identify the category of"), "clip_id", "seconds"),
    ("astronomy", "synthetic star entry", ("lookup", "find", "locate"), ("estimate", "calculate", "predict a value for"), "star_id", "epoch"),
    ("sports", "fictional match record", ("summarize", "recap", "give highlights for"), ("count", "tally", "number of events in"), "match_id", "period"),
]
SPLITS = {"train": FAMILIES[:4], "dev": FAMILIES[4:7], "test": FAMILIES[7:]}
KEY_TYPES = ("string", "integer", "boolean")


def canonical(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def tool(family, obj, op, k1, k2):
    return {
        "name": f"{family}_{op[0]}",
        "description": f"{op[0].capitalize()} a {obj}. {op[1].capitalize()} the specified sample.",
        "parameters": {
            "type": "object",
            "properties": {
                k1: {"type": "string", "description": f"Identifier of the {obj}"},
                k2: {"type": "integer", "minimum": 1, "maximum": 30, "description": "Positive sample parameter"},
                "include_details": {"type": "boolean", "description": "Whether detailed output is wanted"},
            },
            "required": [k1, k2, "include_details"],
            "additionalProperties": False,
        },
    }


def distractor(family):
    return {
        "name": f"{family}_list_profiles",
        "description": "Enumerate profile names in the simulated system; no sample analysis.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    }


def make_dataset(seed=20261225):
    rng = random.Random(seed)
    out = []
    for split, families in SPLITS.items():
        for family, obj, op1, op2, k1, k2 in families:
            funcs = [tool(family, obj, op, k1, k2) for op in (op1, op2)]
            for i, (op, fn) in enumerate(zip((op1, op2), funcs)):
                for j in range(8):
                    ident = f"{family[:2].upper()}-{rng.randrange(100, 999)}"
                    value = rng.randrange(1, 31)
                    details = bool(j % 2)
                    action = op[j % len(op)]
                    # Canonical values are never derived from gold during prediction.
                    true_args = {k1: ident, k2: value, "include_details": details}
                    slots = [
                        f'{k1}="{ident}"; {k2}={value}; include_details={str(details).lower()}',
                        f'{k1}: {ident}, {k2}: {value}, include_details: {"yes" if details else "no"}',
                        f'Use identifier {ident}, parameter {value}, {"with" if details else "without"} details',
                        f'{k1} {ident}; {k2} {value}; details {"on" if details else "off"}',
                    ]
                    slot = slots[j % len(slots)]
                    for kind in ("call", "missing", "unavailable", "irrelevant"):
                        if kind == "call":
                            question = f"Please {action} the {obj}. {slot}."
                            expected = {"tool": fn["name"], "arguments": true_args}
                            available = funcs + [distractor(family)]
                        elif kind == "missing":
                            question = f"Please {action} the {obj}. {k1}={ident}; include_details={str(details).lower()}. The number is unknown."
                            expected = {"tool": None, "arguments": {}}
                            available = funcs + [distractor(family)]
                        elif kind == "unavailable":
                            question = f"Please {action} the {obj}. {slot}."
                            expected = {"tool": None, "arguments": {}}
                            available = [distractor(family)]
                        else:
                            question = f"Explain the difference between a simulation and real observations. Example label {ident}."
                            expected = {"tool": None, "arguments": {}}
                            available = funcs + [distractor(family)]
                        available = list(available)
                        rng.shuffle(available)
                        out.append({
                            "id": f"{split}-{family}-{i}-{j}-{kind}",
                            "split": split, "family": family, "kind": kind,
                            "question": question, "tools": available, "expected": expected,
                        })
    return out


def public_case(case):
    return {"question": case["question"], "tools": case["tools"]}


def manifest(rows):
    return {
        "dataset": "toolcall-synthetic-v1", "seed": 20261225,
        "sha256": fingerprint(rows),
        "splits": {s: {"size": sum(r["split"] == s for r in rows),
                         "families": sorted({r["family"] for r in rows if r["split"] == s})}
                   for s in SPLITS},
    }
