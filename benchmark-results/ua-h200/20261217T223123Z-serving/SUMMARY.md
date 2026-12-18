# H200 Qwen3-8B BF16 serving

Cells show upstream → tuned (percentage improvement).
Medians across 3 runs, 64 requests per run; latencies use per-run means.

| Workload | Request throughput (req/s) | Output throughput (tok/s) | Mean TTFT (ms) | Mean TPOT (ms) |
|---|---:|---:|---:|---:|
| prefill | 1.839 → 2.043 (+11.14%) | 117.667 → 130.775 (+11.14%) | 180.177 → 152.972 (+15.10%) | 5.766 → 5.326 (+7.63%) |
| decode | 2.940 → 2.924 (-0.57%) | 752.762 → 748.455 (-0.57%) | 44.280 → 52.908 (-19.48%) | 5.158 → 5.156 (+0.03%) |
| mixed | 3.785 → 4.115 (+8.72%) | 514.795 → 559.678 (+8.72%) | 98.451 → 87.615 (+11.01%) | 6.770 → 6.234 (+7.92%) |
