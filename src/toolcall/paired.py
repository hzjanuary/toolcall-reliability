"""Original controlled, paired synthetic development cohort. Never invokes tools."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import random
import re
from pathlib import Path

from .dataset import FAMILIES, canonical, fingerprint, tool
from .scoring import report, score

SEED = 2026122502
CANDIDATES = 3
DEV_FAMILIES = FAMILIES[4:7]
KINDS = ("call", "missing", "unavailable", "irrelevant")
# Every group uses the same context format and candidate count in each condition.
# Source holds the requested entity; the distractor belongs to a different entity.
TEMPLATES = (
    'Please {action} the {noun} identified as {ident}. Use only the row with that identifier.',
    'For {noun} {ident}, {action} it using the associated record, not the other row.',
    'Work on {ident}, a {noun}: {action} it. Select values by the matching identifier.',
    'Could you {action} the {noun} {ident}? The table contains more than one record; match the identifier.',
)
IRRELEVANT = ("translate the label of", "rewrite the label of", "spell out the label of",
              "repeat the label of")


def _filler(family, noun, k1, k2, n):
    # Same schema and tool count as relevant tools; no executable endpoints.
    verb = ("archive", "checksum", "tag")[n]
    return tool(family, noun, (verb, verb + " operation"), k1, k2)


def make_pairs(seed=SEED):
    rng = random.Random(seed)
    rows = []
    for family, noun, ops0, ops1, k1, k2 in DEV_FAMILIES:
        for j in range(8):
            op = (ops0, ops1)[j % 2]
            action = op[(j // 2) % len(op)]
            correct = tool(family, noun, op, k1, k2)
            other = tool(family, noun, (ops1, ops0)[j % 2], k1, k2)
            filler0 = _filler(family, noun, k1, k2, 0)
            filler1 = _filler(family, noun, k1, k2, 1)
            ident, decoy = (f"{family[:2].upper()}-{n}" for n in rng.sample(range(100, 999), 2))
            val, decoy_val = rng.sample(range(1, 31), 2)
            details = bool(rng.getrandbits(1))
            # Alternating row order independently of condition; within group order stays fixed.
            positions = [0, 1]
            rng.shuffle(positions)
            tool_positions = [0, 1, 2]
            rng.shuffle(tool_positions)
            pair_id = f"group-{rng.getrandbits(64):016x}"
            template = TEMPLATES[j % len(TEMPLATES)]
            for kind in KINDS:
                # Missing uses a legitimate but unrelated integer field instead of a direct cue.
                # Non-missing also contains the same number of fields.
                src = {k1: ident, k2 if kind != "missing" else "revision": val,
                       "include_details": details}
                distractor = {k1: decoy, k2: decoy_val, "include_details": not details}
                question = template.format(action=IRRELEVANT[j % len(IRRELEVANT)] if kind == "irrelevant" else action,
                                           noun=noun, ident=ident)
                context = [src, distractor]
                candidates = [filler1 if kind == "unavailable" else correct, other, filler0]
                candidate_list = [candidates[p] for p in tool_positions]
                evidence = [context[p] for p in positions]
                expected = {"tool": correct["name"], "arguments": dict(src)} if kind == "call" else {"tool": None, "arguments": {}}
                # Opaque IDs never expose the label; only trusted evaluator sees group_id/kind.
                row_id = fingerprint({"question": question, "tools": candidate_list, "evidence": evidence})[:24]
                rows.append({"id": row_id, "pair_id": pair_id, "split": "dev-v2", "family": family,
                             "kind": kind, "tools": candidate_list, "request": question,
                             "question": question + "\nRecords: " + canonical(evidence),
                             "evidence": evidence, "expected": expected})
    rng.shuffle(rows)
    return rows


def _find_candidate(row):
    # Experimental lexical matching uses only explicit request verb aliases from tool descriptions.
    # The generator stores primary and one synonymous operation in the description; a third may
    # not match, which deliberately reflects a lexical baseline limitation.
    request = row["request"].lower()
    candidates = []
    # Match operation in the first sentence or the description's second verb phrase, never gold.
    for t in row["tools"]:
        desc = t["description"].lower()
        words = desc.split(". ")
        aliases = [words[0].split(" a ", 1)[0], words[1].split(" the specified", 1)[0]]
        if any(re.search(r"\b" + re.escape(a) + r"\b", request) for a in aliases):
            candidates.append(t)
    return candidates[0] if len(candidates) == 1 else None


def predict(row, enforce_source):
    candidate = _find_candidate(row)
    abstain = {"tool": None, "arguments": {}}
    if candidate is None:
        return abstain
    schema = candidate["parameters"]
    k1 = next(k for k in schema["required"] if schema["properties"][k]["type"] == "string")
    matching = [record for record in row["evidence"] if record.get(k1) in row["request"]]
    if len(matching) != 1:
        return abstain
    selected = matching[0]
    args = {}
    for key in schema["required"]:
        if key in selected:
            args[key] = selected[key]
        elif not enforce_source:
            # Deliberately unsafe baseline: fall back to other row's record, no actual tool use.
            matches = [record[key] for record in row["evidence"] if key in record]
            if matches:
                args[key] = matches[0]
        if key not in args:
            return abstain
    return {"tool": candidate["name"], "arguments": args}


def evaluate():
    rows = make_pairs()
    algorithms = {}
    for name, enforce in (("lexical_cross_record_fallback", False), ("lexical_source_checked", True)):
        preds = {r["id"]: predict(r, enforce) for r in rows}
        metrics = report(rows, preds)
        group_scores = defaultdict(list)
        for row in rows:
            group_scores[row["pair_id"]].append(score(row, preds[row["id"]])["exact"])
        algorithms[name] = {"metrics": metrics, "all_four_group_exact": sum(all(v) for v in group_scores.values()) / len(group_scores)}
    return {"cohort": "paired-synthetic-dev-v2", "seed": SEED, "dataset_sha256": fingerprint(rows),
            "groups": len(rows)//4, "n": len(rows), "candidate_count": CANDIDATES,
            "data_scope": "synthetic development only; no model inference; no external tool execution",
            "algorithms": algorithms}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--cases", type=Path, help="Optional generated cases as JSONL; includes evaluator labels.")
    args = p.parse_args()
    result = json.dumps(evaluate(), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(result)
    else:
        print(result, end="")
    if args.cases:
        args.cases.write_text("".join(canonical(r) + "\n" for r in make_pairs()))

if __name__ == "__main__":
    main()
