# Qwen3-4B development GPU pilot

Measured on 2026-12-25 in Google Colab with one Tesla T4. Source: `0128e0c7d0b4b5875d7a5042866cb7aa71feaf6e`. Original synthetic development subset, 24 of 192 cases, three tool families. This is not a held-out test or BFCL result, and no fine-tuning or tool execution was performed.

| Metric | Result |
|---|---:|
| Exact match | 16/24 (66.67%) |
| Required-call exact | 7/8 (87.50%) |
| Abstention exact | 9/16 (56.25%) |
| False calls among abstentions | 7/16 (43.75%) |
| Missing-information false calls | 6/6 (100%) |
| Parse rate | 24/24 (100%) |
| Median generation latency | 1.492 s |
| P95 generation latency | 2.007 s |
| Peak allocated CUDA memory | 7.58 GiB |

Pinned model: Qwen/Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, FP16, greedy decoding, 160-token limit. Latency is synchronized generation only, excludes tokenization/download and may include a cold first call. Peak allocated memory is PyTorch allocator usage, not total device usage.

The strongest failure in this small dev sample was filling in missing arguments instead of abstaining. Future experiments should compare explicit validation and abstention policies on the same dev cases, then evaluate once on the family-held-out test set. Do not directly compare this dev subset against the full synthetic test heuristic. The raw records, manifest, and summary alongside this report preserve the measured outputs.
