# H200 full-group kernel benchmarks

This Codex-prepared package tunes and benchmarks unified attention using the
same implementation and upstream baseline as the H200 Qwen3-8B E2E experiment:

- Implementation: `f363c5dec3ee3d18f10adcff376dd1be4648a25d`.
- Upstream baseline: `9b2d6eb3461a28fe0309df343b612149db523a05`.

`--full-group-only` checks out that implementation separately. Although the
reproduction branch also contains a heads-per-program experiment, this mode
uses the original full-group tuner and kernel, with no head-splitting options.
The upstream submission branch is not modified.

## Use the existing E2E environment

Run inside the same container and activated Python environment used for E2E.
Keep PyTorch, Triton, vLLM, and the driver unchanged. No model weights or downloads
are required: the package includes the model configurations and synthetic
workloads. Stop other GPU jobs before measuring.

Update the reproduction checkout, which must have its Git history available:

```bash
git switch ua-offline-heads-h200-repro-20261210
git pull --ff-only origin ua-offline-heads-h200-repro-20261210
```

For a fresh checkout:

```bash
git clone --branch ua-offline-heads-h200-repro-20261210 \
  https://github.com/sarah12121212/vllm.git vllm-h200
cd vllm-h200
```

Use the E2E environment's Python throughout; do not reinstall vLLM or upgrade
dependencies for this comparison. The recorded E2E run used Python 3.14.10,
PyTorch `2.14.0+cu132`, Triton `3.8.0`, and vLLM `0.35.0`. These versions describe
that run; the package records the actual environment each time.

```bash
python -VV
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))'
python -c 'import pytest, tblib'
```

If pytest or tblib is missing, install only those test dependencies into the
active environment, then check that the E2E package versions remain unchanged.
Choose an output directory with space for two source worktrees, generated
profiles, candidate data, logs, and Triton's compilation cache.

## Preview and run

Replace `/work/h200-serving` below with the E2E output directory containing
`environment.json` and `plan.json`. `--e2e-results` checks the recorded Python,
PyTorch, Triton, vLLM, Transformers, Hugging Face Hub, and source revisions before
GPU work. It cannot establish that driver settings or GPU clocks stayed unchanged;
the new run records `nvidia-smi` output separately.

Preview the plan without importing PyTorch, allocating GPU tensors, or creating
output directories:

```bash
python benchmarks/kernels/ua_h200_repro/run.py \
  --full-group-only --output /work/h200-full-group-kernels \
  --e2e-results /work/h200-serving
```

Run tuning, benchmarking, and kernel tests in the background:

```bash
nohup python -u benchmarks/kernels/ua_h200_repro/run.py \
  --full-group-only --output /work/h200-full-group-kernels \
  --e2e-results /work/h200-serving \
  --stage all --execute --resume \
  > /work/h200-full-group-kernels.log 2>&1 &
echo $!
tail -f /work/h200-full-group-kernels.log
```

Omit `--e2e-results` if those files are unavailable; the new run still captures
its own environment, but does not verify a match to E2E. `--device cuda:1` selects
the second visible GPU; the default is `cuda:0`. Expect several hours of tuning.
The runner logs progress per workload; one workload can take many minutes.

## What runs

1. FP32-reference smoke checks for GQA-7, FP8 queries with KV block size 16,
   pointer tiles spanning KV blocks, and short verification queries.
2. Native offline tuning: three shuffled rounds per candidate, 10 ms warmup and
   a 50 ms measurement target, with full query-head groups throughout.
3. A five-round comparison of upstream, the implementation forced to use its
   heuristics, and the implementation loading the newly generated profiles.
   Each workload uses identical synthetic inputs across variants; their order
   rotates between rounds. Every variant is checked against an FP32 reference.
4. `tests/kernels/attention/test_triton_unified_attention.py` on both source
   revisions, with the same environment and selected GPU. Exit codes, complete
   logs, and JUnit XML retain failures and skips.
5. CSV, JSON, and Markdown summaries, including regressions and variability.

| Workload set | Tuned | Evaluated |
| --- | ---: | ---: |
| Synthetic attention, BF16 | 120 | 120 |
| Synthetic attention, FP8 | 28 | 28 |
| Qwen3-8B shapes, BF16 | 35 | 35 tuning + 12 held-out |
| Qwen3-32B shapes, BF16 | 35 | 35 tuning + 12 held-out |
| Total | 218 | 242 |

These are the frozen workload definitions used by the earlier reproduction
package. The synthetic set includes all 20 GQA-7 cases, full attention and
sliding windows, decode/prefill/mixed batches, KV blocks 16/64, and fixed cache
pools of 2048/32768 blocks. Held-out Qwen shapes are never tuned. The current
native tuner controls allocation and candidate selection; this is a fresh
measurement, not a reconstruction of unspecified settings from an older run.

Graph-replay timing uses the original kernel experiment's routine with no cache
flushing. A graph captures ten calls on the fast path with five warmup replays;
slow calls use adaptive graph sizes and warmup. Measurement targets 50 ms per
round; results use median latency across five rounds. Reference tolerances are
`atol=0.025, rtol=0.01` for BF16 and `atol=0.05, rtol=0.10` for FP8, with TF32
disabled in the reference.

## Resume, inspect, and collect

Repeat the same background command to resume. Completed tuning workloads and
comparison rows are retained; the interrupted workload is repeated. Changed
code, options, or software versions require a new output directory. Keep the
same selected jobs and measurement options when resuming.

For a smaller initial check, use a separate output directory and add
`--jobs qwen3-8b --skip-kernel-tests`. This tunes 35 cases and evaluates 47;
per-workload numerical checks still run. `--tune-rounds` and `--benchmark-rounds`
can shorten exploratory runs, but report those choices separately.

The output includes:

- `SUMMARY.md`, `summary.json`, `raw_results.csv`: aggregate and per-workload
  results. Summaries remain `PARTIAL` until all selected performance cases finish.
- `profiles/full-group/`, `tuning/full-group/`, `comparisons/`: generated profiles,
  raw candidate timings, selected keys/configurations, reference checks, and every
  benchmark round. Missing tuned-profile matches stop the comparison.
- `provenance.json`, `environment.json`, `cuda-environment.json`: exact revisions,
  code/data hashes, software versions, CUDA runtime, device, and driver output.
- `e2e-environment-check.json`: software comparison when `--e2e-results` is given.
- `commands.jsonl`, `logs/`, `pytest-implementation.xml`, `pytest-upstream.xml`,
  `kernel-tests.json`: executed commands and complete test outcomes.

Regenerate a summary without running GPU work:

```bash
python benchmarks/kernels/ua_h200_repro/run.py \
  --full-group-only --output /work/h200-full-group-kernels \
  --stage summarize
```

Archive the output directory and outer log together, excluding the reproducible
`source-checkout/` and `upstream-checkout/` worktrees if space is limited:

```bash
tar --exclude=h200-full-group-kernels/source-checkout \
  --exclude=h200-full-group-kernels/upstream-checkout \
  -czf /work/h200-full-group-kernels.tar.gz -C /work \
  h200-full-group-kernels h200-full-group-kernels.log
```

Local preparation checks do not replace CUDA execution. The kernel benchmarks
measure attention latency; they do not reproduce or diagnose the E2E TTFT gap.
