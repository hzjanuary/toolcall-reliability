# Controlled paired synthetic development cohort

**Status:** deterministic offline heuristic experiment, not an LLM result. This cohort lives alongside, and does not replace, the original v1 dataset or its recorded T4 run.

The v1 Qwen3-4B FP16 dev24 pilot produced 6 false calls on 6 missing-information scenarios. However, v1 leaked simple task-type cues via a fixed missing-information phrase, repeated irrelevant question, and different counts of candidate tools. V2 investigates the effect of requiring that arguments be grounded in a matching source record while holding several of those surface factors constant.

## Frozen protocol

Seed 2026122502. 24 groups and 96 rows across geometry, calendar, and weather (8 paired groups each). Four conditions per group are complete request, missing matching-record field, unavailable tool, and irrelevant request. Each has exactly three candidate tools with the same schema shape, two source rows with three fields each, and randomized row/candidate order shared across conditions within a group. A known complete request is paired against a missing value by substituting the matching source's numeric field name with a revision field, leaving its numeric value and the decoy row intact. The unavailable condition replaces exactly the matching candidate with a nonmatching operation; the irrelevant condition changes only the requested operation to one outside the tool catalogue. Four templates and lexical operation paraphrases vary among groups. IDs are opaque and evaluator metadata is excluded from predictions. Canonical SHA-256: 528fb3946f627857dac95790d9919bf107aa7f7a5872f4ffca5bc5485591f0a6.

```sh
PYTHONPATH=src python -m toolcall.paired --out /tmp/paired-v2.json --cases /tmp/paired-v2.jsonl
cmp /tmp/paired-v2.json results/paired-dev-v2.json
```

## Offline result

Both baselines share identical lexical matching and differ only in missing-field behavior. The fallback baseline fills missing required fields from another record; the checked baseline abstains rather than mixing sources. Neither executes tools.

| Metric (same 96 cases) | Cross-record fallback | Source checked |
|---|---:|---:|
| Exact | 72/96 (75%) | 90/96 (93.75%) |
| Required-call exact | 18/24 (75%) | 18/24 (75%) |
| False calls among abstentions | 18/72 (25%) | 0/72 (0%) |
| Missing-field false calls | 18/24 (75%) | 0/24 (0%) |
| All four cases correct in a paired group | 0/24 (0%) | 18/24 (75%) |
| Balanced exact | 75% | 87.5% |

All predictions parse and all emitted calls satisfy the limited schema, even incorrect cross-record calls. Six expected calls are missed by both baselines because a third paraphrase is not recognized by their lexical matcher. This is why schema validity alone is insufficient to prevent wrong calls.

The intervention effect is deterministic and built into the heuristic and generator; it is not evidence of model learning or real-world safety. Although v2 controls candidate count, prompt format, record count, and explicit task-label cue, shortcut confounds remain: `revision` identifies this specific missing case, synthetic identifier formats and schemas recur, lexical operations are templated, and the irrelevant operations are chosen from a small known vocabulary. No claim of complete elimination of all confounds, unseen model generalization, or equivalence to BFCL. Development results must not be presented as test results.

## Next GPU experiment (not yet run)

Use the same pinned Qwen3-4B-Instruct-2507 FP16 checkpoint as the prior pilot, the same T4 or report the actual GPU; greedy decoding, 160 generation tokens. Freeze an identical 24-group cohort (all 96 rows, or a preselected 6 complete groups if compute is limited) for both arms and preserve exact row IDs/dataset hashes and raw outputs. Compare two prompts:

A. Original strict JSON protocol: select an applicable exposed tool, supply required schema arguments; otherwise return a null tool.
B. Identical protocol plus explicit source check: only copy or derive arguments from the matching entity row; do not substitute other fields/rows; if information is insufficient, a tool is unavailable, or the request does not require a call, abstain and leave arguments empty. In a real user interaction this would route to clarification, but here the scored output is the same null-tool JSON, with no explanatory text.

Score both on the same IDs, reporting paired change in correct and false calls, per-category and group consistency, schema valid vs semantically correct calls, and real latency/memory only after inference. Use this cohort only for prompt selection; design fresh human-authored templates and held-out families before claiming transfer. No fine-tuning or external tool execution is needed.
