# H200 full-group offline tuning results

Status: complete (242/242 workloads).

Positive reductions mean lower geometric-mean latency.

| Set | Workloads | Reduction vs upstream | Improved >5% | Regressed >5% |
|---|---:|---:|---:|---:|
| Benchmark workloads, BF16 | 120 | 56.9% | 120 | 0 |
| Benchmark workloads, FP8 | 28 | 49.7% | 28 | 0 |
| Qwen3, tuning set | 70 | 38.4% | 70 | 0 |
| Qwen3, unseen workloads | 24 | 39.8% | 22 | 1 |
| BF16 GQA-7 subset | 20 | 62.3% | 20 | 0 |

Full query-head groups used throughout.

All recorded rows passed FP32-reference checks; any failure stops the run.
See comparisons/ for per-round timings, tolerances, keys and configurations.
Durations: commands.jsonl; pytest results: kernel-tests.json.
Kernel test exit codes: {'implementation': 1, 'upstream': 0}.
