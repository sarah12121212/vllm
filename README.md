# B580 offline unified-attention benchmark evidence

This branch contains the raw data, profiles, and experiment harnesses supporting
the B580 kernel and Qwen3-4B serving results. It is separate from the implementation
branch. Both experiments use full query-head groups; neither tunes heads per program.

## Recorded results

| Experiment | Raw outputs | Summaries and methods |
|---|---|---|
| 97 attention workloads: 87 BF16, 10 FP8 | [CSV](recorded/kernel-comparison/raw_results.csv), [per-case rounds, launch settings, and correctness checks](recorded/kernel-comparison/cases) | [Summary](recorded/kernel-comparison/summary.json), [plan](recorded/kernel-comparison/plan.json), [environment](recorded/kernel-comparison/environment.json) |
| Kernel profile generation: two rounds per candidate | [Candidate measurements](recorded/kernel-tuning/cases), [97 workloads](recorded/kernel-tuning/workloads.json) | [Selected profiles](recorded/kernel-comparison/profiles), [tuning plan](recorded/kernel-tuning/plan.json) |
| Qwen3-4B serving: 81 benchmarks, 648 timed requests | [All 81 detailed result files](recorded/serving/evaluation/results), [client logs](recorded/serving/evaluation/logs) | [CSV](recorded/serving/comparison.csv), [report including per-round throughput variation](recorded/serving/final-report.json), [evaluation plan](recorded/serving/evaluation/plan.json) |
| Serving setup and profile generation | [Exact recorded client commands](recorded/serving/evaluation/commands.jsonl), [server commands and sanity checks](recorded/serving/evaluation), [candidate measurements](recorded/serving/tuning) | [Profiles](recorded/serving/configs), [31 tuning workloads](recorded/serving/workloads.json), [profile coverage](recorded/serving/coverage-summary.json) |

Kernel latency reductions versus the upstream snapshot are 19.1% for BF16 and
18.2% for FP8, using the geometric mean across workloads. Each workload has three
rounds for each of upstream, implementation without profiles, and implementation
with profiles. All 291 FP32-reference checks passed and all 97 tuned cases loaded
the expected configuration.

Serving uses nine request shapes, three variants, three rounds, eight timed
requests and two warmups per benchmark. The report compares medians of three run
means. Prefill-heavy throughput improved 7.40–10.39%; decode throughput was
essentially unchanged. Raw latency-change percentages in `comparison.json` and
`final-report.json` are negative for improvements; the PR tables express latency
reductions as positive percentages. The 27 basic-answer checks and 31 kernel
comparisons are sanity checks, not a broad model-quality evaluation.

## Revisions and timing

| Component | Revision |
|---|---|
| Upstream baseline, both experiments | `9b2d6eb3461a28fe0309df343b612149db523a05` |
| Kernel evaluation implementation | `f363c5dec3ee3d18f10adcff376dd1be4648a25d` |
| Kernel profile generation | `a9ca3a68f16d902328ff0d4faa8b034f16dd539d` |
| Serving and model-resident profile generation | `53be3212d65538cb5ce02b1792baf2d0a856a105` |
| Qwen/Qwen3-4B weights and tokenizer | `1cfa9a7208912126459214e8b04321603b3df60c` |

Both experiments used one Intel Arc B580, Python 3.14.6, PyTorch `2.15.0+xpu`,
Triton `3.9.0+xpu` / `triton-xpu 3.9.0`, `vllm-xpu-kernels 0.1.18`, Transformers
5.26.0, Intel Graphics Compiler 2.41.15, and GPU driver build 39758.17. The installed
vLLM distribution version is also retained in the environment files; the harnesses
import the checked-out source revisions explicitly. These artifacts record the
environment rather than supplying a complete container image.

The kernel experiment reuses Intel benchmark shapes and their allocator, with
separate contiguous Q/K/V and fixed KV pools. It uses graph replay with a separate
256 MiB buffer write before each replay to displace cached data. GPU event timing
excludes that write; compiled kernels remain warm. Warmup and measurement budgets
are 10/50 ms. This is a local experiment, not an upstream vLLM CI run or a replay of
the remote CI profiler's timing method.

Serving profiles were tuned with weights resident in a warmed worker, using warm
graph replay. They match serving strides, the 142-block-per-layer pool, and graph
key bounds. Serving timing is ordinary `vllm bench serve`, with no cache eviction
or diagnostic hook in the measured servers. An untimed coverage run checks profile
selection. The tuning workloads came from an untimed probe plus decode context
samples; the reproduction launcher replays those recorded 31 inputs directly.

**Keep the kernel and serving profile directories separate when reproducing these
tables.** They were tuned with different inputs and timing. One shared anchor has
different GRF choices; the later combined configuration set keeps the serving
choice. Substituting that combined set would change the original kernel experiment.

## Reproduce

Activate a working XPU vLLM environment matching the versions above. The machine
needs an available B580; serving additionally requires the BF16 model weights.
The commands below do not install or change the Python environment.

From a clone of this evidence branch, first verify hashes and recompute summaries
using only the Python standard library:

```bash
python reproduce.py verify
```

Create clean source worktrees at the measured revisions. `SOURCE` is an existing
clone of `sarah12121212/vllm` with these commits available; `RUN_BASE` is a new
directory on a disk with enough room for the model and generated results.

```bash
SOURCE=/path/to/vllm
RUN_BASE=/path/to/b580-reproduction
mkdir -p "$RUN_BASE"
git -C "$SOURCE" fetch origin ua-offline-tuning-upstream
git -C "$SOURCE" worktree add --detach "$RUN_BASE/kernel-source" f363c5dec3ee3d18f10adcff376dd1be4648a25d
git -C "$SOURCE" worktree add --detach "$RUN_BASE/serving-source" 53be3212d65538cb5ce02b1792baf2d0a856a105
git -C "$SOURCE" worktree add --detach "$RUN_BASE/baseline-source" 9b2d6eb3461a28fe0309df343b612149db523a05
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir "$RUN_BASE/Qwen3-4B"

python reproduce.py prepare --work-dir "$RUN_BASE/run" \
  --kernel-source "$RUN_BASE/kernel-source" \
  --serving-source "$RUN_BASE/serving-source" \
  --baseline-source "$RUN_BASE/baseline-source" \
  --model "$RUN_BASE/Qwen3-4B"
```

`prepare` verifies clean source revisions, stages fresh output directories, copies
the recorded profiles, and relocates the archived harnesses' paths. It does not
run any GPU work. Kernel tuning/evaluation use the included frozen source snapshots;
serving uses the full source worktrees. Original artifacts are never overwritten.

Run the comparisons using the supplied profiles:

```bash
python reproduce.py kernel-bench --work-dir "$RUN_BASE/run"
python reproduce.py serving-coverage --work-dir "$RUN_BASE/run"
python reproduce.py serving-bench --work-dir "$RUN_BASE/run"
```

To regenerate profiles as well, use a separate fresh `--work-dir` and run the
following after `prepare`, before the comparisons:

```bash
python reproduce.py kernel-tune --work-dir "$RUN_BASE/run-retuned"
python reproduce.py kernel-bench --work-dir "$RUN_BASE/run-retuned"
python reproduce.py serving-tune --work-dir "$RUN_BASE/run-retuned"
python reproduce.py serving-coverage --work-dir "$RUN_BASE/run-retuned"
python reproduce.py serving-bench --work-dir "$RUN_BASE/run-retuned"
```

Kernel tuning uses two shuffled rounds per candidate; serving tuning uses three,
with the original 10/50 ms budgets. New winners and timings can vary with the
software stack and run-to-run noise. The runner promotes regenerated kernel
profiles and expected selections into the new comparison directory. Harnesses
resume completed cases, so use a fresh directory to start an independent repeat.

The runner writes controller logs under each experiment's `logs` directory.
Kernel outputs appear in `kernel-comparison/{raw_results.csv,cases,summary.json}`;
serving outputs appear in `serving/evaluation/{results,commands.jsonl,summary.json}`
and `serving/comparison.json`. Serving uses local port 18081. All workloads run
sequentially; run them on an otherwise idle GPU.

The preserved scripts and command records retain historical absolute paths for
auditability. `reproduce.py` changes paths and substitutes the recorded tuning
input list; it does not change candidate spaces, scoring, timing, server settings,
or measured request families. The original `pipeline.py` is archived for context;
use the launcher above rather than executing it with its old paths.

No H200 results, model weights, compilation caches, or access credentials are
included in this evidence branch.
