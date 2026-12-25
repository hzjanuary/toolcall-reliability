# ToolCall Reliability

**A reproducible, synthetic held-out tool-family pilot for small local language models.** This project asks whether a system produces the right tool and exact typed arguments or reliably abstains when a required parameter is missing, a relevant function is unavailable, or no tool is appropriate. It never executes tools or accesses external services as part of an evaluation.

This release establishes a deterministic baseline and model evaluation harness. **No LLM inference, fine-tuning, GPU performance measurement, or BFCL leaderboard result has been completed yet.** All current scores are from the original synthetic pilot.

## Research questions

1. Does selective tool calling outperform forced calling when some requests are impossible or irrelevant?
2. How often does a model pick the right tool but produce wrong arguments or invalid JSON?
3. Can a small model improve over a deterministic lexical baseline on genuinely held-out tool families?
4. Can improvements survive independent external evaluation without a rise in invalid calls or missed required calls?

## Reproduce the pilot

Python 3.10+; the deterministic evaluator requires only the standard library.

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m toolcall.evaluate --out results/replay.json
cmp results/pilot.json results/replay.json
```

The generator creates 768 cases across 12 mutually disjoint tool families. Each family includes two mock operations; the generated scenarios consist of 25% required calls and 75% abstention cases (equally divided among missing arguments, unavailable tools and irrelevant requests). Original synthetic identifiers and schemas are not drawn from BFCL or user records. The split is fixed:

| Split | Families | Cases |
| --- | ---: | ---: |
| Train (reserved for later supervised learning) | 4 | 256 |
| Development (threshold selection) | 3 | 192 |
| Test (held-out family pilot) | 5 | 320 |

The frozen manifest is recorded in [results/pilot.json](results/pilot.json) and checked in tests. The baseline sees only the request and available tool schemas, never expected labels. The fixed threshold grid is chosen by balanced exact-match accuracy on development families, then applied without tuning to the test set. Greedy models use a strict JSON protocol: one object containing tool name and exact arguments, or an explicit null-tool abstention. No fuzzy JSON repair, retries, execution, or inference of absent values.

### Measured CPU pilot (2026-12-25)

| Method | Exact accuracy | Balanced exact | Required-call exact | False calls on abstention cases |
| --- | ---: | ---: | ---: | ---: |
| Always abstain | 75.00% | 50.00% | 0.00% | 0.00% |
| Forced lexical | 21.875% | 43.75% | 87.50% | 100.00% |
| Selective lexical | 96.875% | 93.75% | 87.50% | 0.00% |

Balanced exact gives equal weight to exact-match performance on required calls and abstention cases; this prevents the 75% abstention fraction from masking failed calls. The selective lexical baseline selected threshold 0.2 and margin 0 on development. Its test errors were incorrect tool selection on 10 of 80 required calls; all emitted calls conformed to their chosen tool's schema. The full report includes parse/protocol validity, schema validity over emitted calls, tool accuracy, missing calls, and separate breakdowns by family and case type. An unparseable output is never counted as a correct abstention: its failure is recorded separately in protocol/parse metrics.

This is a **templated synthetic pilot**, designed to establish a strict evaluator and meaningful negative controls, not to demonstrate generalization. The high lexical result is expected for the regular parameter strings, and is a useful floor before any model is trained. Held-out families share a generator, schema shapes and linguistic templates. Dataset labels and test outcomes are public, so this is not a hidden or third-party benchmark. It is inappropriate to interpret these as production reliability or compare them directly against published BFCL scores. The pilot does not exercise parallel calls, stateful multi-turn execution, arbitrary JSON Schema, network tools, or free-form real-world requests.

## Optional local GPU / Colab baseline

The supplied [Colab notebook](notebooks/toolcall_gpu_pilot.ipynb) and CLI use **Qwen/Qwen3-4B-Instruct-2507**, pinned to [revision cdbee75f17c01a7cc42f958dc650907174af0554](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/commit/cdbee75f17c01a7cc42f958dc650907174af0554), licensed Apache-2.0. No model weights are redistributed.

The notebook is standalone (it materializes the exact package source from its embedded snapshot). It first runs the offline CPU suite, then checks for CUDA; the optional GPU cell is a capped 24-case **development-only** pilot, 160 generated-token limit per request. It requires approximately 8 GB of model weights plus runtime overhead. It fails closed if CUDA is unavailable, does not silently fall back to CPU, does not execute any requested functions, and does not send inference requests to an API provider. A full development run should precede the held-out test. No fine-tune is launched by default.

```sh
# Install only after selecting a compatible CUDA torch runtime.
pip install -r requirements-gpu.txt
PYTHONPATH=src python -m toolcall.infer --split dev --limit 24 --run-dir runs/qwen-dev24
# Continue same partial dev cohort with identical flags and runtime; completed rows resume.
PYTHONPATH=src python -m toolcall.infer --split dev --limit 24 --run-dir runs/qwen-dev24
# Evaluate the full test only after development is frozen:
PYTHONPATH=src python -m toolcall.infer --split test --run-dir runs/qwen-test
```

Run manifest includes exact data/source fingerprints, model revision, inference settings, GPU, CUDA and package versions. Per-case response, latency, token counts and peak allocated memory are saved with no-clobber atomic local records; incompatible resumes fail closed. Summary requires a complete selected cohort. Timings exclude download and tokenization, and may include a cold first generation; report hardware and method rather than interpreting them as end-user response latency. Archive the run directory after execution (or during an interrupted run); the notebook provides a download cell. Use local runtime disk rather than Drive for checkpoint atomicity. After upload/restoring a checkpoint locally, use the same command, runtime and manifest.

A predeclared release gate for supervised LoRA: evaluate base and adapter under identical decoding parameters and test instances, preserve train-only families, never train on BFCL, publish per-family tradeoffs and failures rather than only the mean. Train only on independently authorized, generated or rights-cleared data with separate development and evaluation. Consider adding harder template/argument and alternative-tool distractors before training, because the current lexical pilot leaves little meaningful room for improvement. Do not release adapters or claim accuracy gains until actual paired results exist. No automated upload/publish is in this repository.

## External evaluation and license boundary

The [Berkeley Function Calling Leaderboard V4](https://gorilla.cs.berkeley.edu/leaderboard) is the reference external benchmark and uses its own official protocol, which includes AST-based comparisons, multi-turn and agentic evaluation. The [official implementation](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) is the correct method for comparable scoring. The leaderboard currently documents commit `f7cf735` and package `bfcl-eval==2025.12.17` for its reproduced scores; independently resolve the full revision and current official model configuration before actually running. The [dataset card](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) marks the dataset Apache-2.0; use the official loaders and verify the terms of the exact external data revision. We have not downloaded, trained on, copied, or scored any BFCL examples. No claim of leaderboard performance is made. External data should be evaluation-only and kept separate from synthetic training and hyperparameter selection.

Source/license for our original generated code and pilot is MIT. Cite upstream BFCL and Qwen separately if you run them. Third-party data/weights remain under their respective source terms.

## Files

- `src/toolcall/dataset.py`: fixed synthetic data generator, family split, manifest.
- `src/toolcall/scoring.py`: strict JSON parser, typed-schema subset and report metrics.
- `src/toolcall/evaluate.py`: three deterministic baselines and CLI.
- `src/toolcall/infer.py`: optional model inference with fail-closed resumable checkpoints.
- `tests/`: regression tests, including malformed JSON, missing arguments, duplicate keys, bool/int conflation, wrong but schema-valid arguments and checkpoint conflicts.
- `results/pilot.json`: measured offline results; byte-identical replay verified.
- `notebooks/toolcall_gpu_pilot.ipynb`: capped GPU baseline workflow, not executed here.

## Controlled development cohort v2

See [paired development study](docs/paired-dev-v2.md) for a separate 96-case controlled synthetic development cohort, exact offline source-checking comparison, remaining shortcut confounds, and the proposed matched Qwen prompt experiment. The original v1 pilot, published T4 raw evidence, and benchmark protocol remain unchanged.
The [v1 synthetic dataset on Hugging Face](https://huggingface.co/datasets/hzjanuary/toolcall-reliability) contains the original train/dev/test splits only; it does not contain this separate v2 development cohort.
