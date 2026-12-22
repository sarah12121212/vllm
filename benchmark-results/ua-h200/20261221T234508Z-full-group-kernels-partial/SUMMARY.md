# H200 full-group offline tuning results

Status: PARTIAL (0/242 workloads).

Positive reductions mean lower geometric-mean latency.

| Set | Workloads | Reduction vs upstream | Improved >5% | Regressed >5% |
|---|---:|---:|---:|---:|

Full query-head groups used throughout.

All recorded rows passed FP32-reference checks; any failure stops the run.
See comparisons/ for per-round timings, tolerances, keys and configurations.
Durations: commands.jsonl; pytest results: kernel-tests.json.
Kernel test exit codes: not run yet.
