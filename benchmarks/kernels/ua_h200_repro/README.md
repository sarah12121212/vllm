# H200 heads-per-program experiment

For the first offline-tuning PR's 242-workload kernel comparison, use the
[full-group kernel instructions](KERNELS.md). That mode uses the same pinned
implementation and baseline as the H200 end-to-end run.

For the first offline-tuning PR, use the separate [full-group serving runner](SERVING.md).
It automatically generates matching profiles and then runs the end-to-end
upstream / heuristic / tuned comparison without heads per program.

This temporary branch adds reproduction scripts to the heads-per-program change
at `44e54eec68ae15d835d7491c778352dcd9e0a279`. It makes no changes to the
production tuner, configuration loader, attention kernel, or repository tests.

The default run tunes configurations and repeats the 242-workload kernel
comparison used for the preceding offline-tuning results. It measures:

1. Unmodified upstream attention at
   `9b2d6eb3461a28fe0309df343b612149db523a05`.
2. The heads-per-program kernel using its existing full-group heuristics.
3. The same kernel loading newly tuned configurations, including smaller head
   groups where supported.

Add `--include-full-group` to independently retune with only `"MAX"` and measure
a fourth variant on the same card and software stack. This is the recommended
comparison for isolating the benefit of head splitting. It adds another tuning
pass; it does not reuse the old full-group measurements or configurations.

## Workloads

| Set | Tuned workloads | Evaluated workloads | Settings |
| --- | ---: | ---: | --- |
| Synthetic attention, BF16 | 120 | 120 | Q/KV heads 32/8, 64/8, 64/4, 28/4; head size 128 |
| Synthetic attention, FP8 | 28 | 28 | Q/KV heads 64/8; FP8 Q/K/V, BF16 output |
| Qwen3-8B | 35 | 35 tuning + 12 held-out | BF16, head size 128, block size 16, TP 1 |
| Qwen3-32B | 35 | 35 tuning + 12 held-out | BF16, head size 128, block size 16, TP 1 |

The synthetic set retains the original decode, prefill, four-by-2048 prefill,
long-context, and 248-decode-plus-eight-prefill batches. It uses block sizes
16/64, cache pools of 2048/32768 blocks, and full attention or windows of
256/8192 tokens as applicable. Heavy batches and FP8 performance workloads use
block size 64, matching the original set. All 20 GQA-7 cases are retained.
Held-out Qwen workloads are evaluated but never tuned.

`workloads.py` contains the frozen sequence lists. `models.json` contains the
model configurations; **no model weights or Hugging Face downloads are needed**.
The Qwen configurations came from revisions
`b968826d9c46dd6066d109eabc6255188de91218` (8B) and
`9216db5781bf21249d130ec9da846c4624c16137` (32B).

## Prepare the reserved machine

Use one free NVIDIA H200 and an installed CUDA vLLM environment compatible with
this checkout. Use NVIDIA Triton, not the Intel XPU Triton package.
The earlier experiment used `vllm/vllm-openai:v0.33.0`, PyTorch 2.14.0+cu130,
and Triton 3.8.0. Its exact rerun environment and commit were not supplied with
the final CSV, so matching that software stack cannot be guaranteed. Record the
stack actually used and keep all comparison variants on it.

Clone this branch without `--depth` so the pinned upstream baseline is present:

```bash
git clone --branch ua-offline-heads-h200-repro-20261210 \
  https://github.com/sarah12121212/vllm.git vllm-ua-heads
cd vllm-ua-heads
```

Install the checkout using vLLM's CUDA installation workflow. For an environment
with compatible precompiled extensions, the editable-install pattern is:

```bash
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
uv pip install pytest tblib
```

Use that environment's Python for every command below. vLLM's performance
guidance calls for Python 3.14.4+ or 3.13.13+; using a different version from the
earlier experiment is another reason to keep a fresh full-group control.
Check CUDA and the editable checkout before starting a long run:

```bash
python -VV
python -c 'import torch, vllm; print(torch.__version__, torch.version.cuda); print(vllm.__file__); print(torch.cuda.get_device_name(0))'
```

The scripts default to pointer loads, QKV-sliced queries, interleaved K/V,
16 segments, TP 1, and seed 0. The threshold comes from the current native
tuner (`128 // KV heads`). These reproduce the recorded workload shapes and
execution paths. Input allocation uses the current native tuner; exact random
tensors and an unavailable older software environment are not reconstructed.

## Run everything

Choose an output directory outside the checkout, with room for Triton's compile
cache, generated profiles, candidate timings, and logs. Sequential tuning can
take several hours, especially with the expanded head-group search.

Preview the plan without importing PyTorch or running GPU work:

```bash
python benchmarks/kernels/ua_h200_repro/run.py \
  --output /work/h200-heads-results --include-full-group
```

Run the complete experiment in the background:

```bash
nohup python -u benchmarks/kernels/ua_h200_repro/run.py \
  --output /work/h200-heads-results \
  --stage all --execute --resume --include-full-group \
  > /work/h200-heads-run.log 2>&1 &
echo $!
tail -f /work/h200-heads-run.log
```

Omit `--include-full-group` for the original three-variant comparison. Keep this
choice, the selected jobs, and all measurement options the same when resuming.
`--device cuda:1` selects the second visible GPU; otherwise `cuda:0` is used.

The `all` stage runs:

1. Pointer-mode numerical smoke checks: GQA-7 with a split group, FP8 queries at
   block size 16, tiles spanning multiple KV blocks, and short verification.
2. Native candidate generation, validation, timing, and shared-key selection.
   Tuning uses three shuffled rounds per candidate.
3. Profile merging in the original order: Qwen first, then synthetic workloads;
   synthetic entries replace exact duplicate anchors. Replacements are recorded.
4. The same 242-workload comparison, with five rotating/alternating rounds per
   workload and median latency reporting.
5. The complete `test_triton_unified_attention.py` on this branch and on a
   detached upstream-baseline worktree, using the same environment and GPU.
   Test failures and skips are retained in logs and JUnit XML.
6. CSV, JSON, and Markdown result summaries.

The timer preserves the original experiment's graph-replay routine: no cache
flushing, a 50 ms measurement target, five graph warmup replays on the fast path,
and a 10 ms warmup target on the slow path. CUDA compilation is warmed before
reported benchmark measurements. `--tune-rounds` and `--benchmark-rounds` can
shorten an exploratory run; use a new output directory and report the change.

## Stages, resuming, and subsets

`--execute` is required for GPU stages. Without it, commands only print the plan.
Available stages are `smoke`, `tune`, `compare`, `kernel-tests`, and `summarize`.
For example, after tuning has completed:

```bash
python benchmarks/kernels/ua_h200_repro/run.py \
  --output /work/h200-heads-results --include-full-group \
  --stage compare --execute --resume
```

`--resume` skips completed tuning workloads and completed benchmark rows. An
interrupted tuning workload or benchmark row is repeated. Changes to code,
settings, or software versions require a new output directory. Do not move the
output directory midway through a run. The runner stops on numerical failures,
missing profiles, or unexpected errors; it does not discard failed workloads.
Resource-limit rejections from the native tuner are retained in candidate data.

To start with a small subset, use a separate directory and job IDs from the plan:

```bash
python benchmarks/kernels/ua_h200_repro/run.py \
  --output /work/h200-heads-small --stage all --execute --resume \
  --jobs qwen3-8b --skip-kernel-tests
```

`--skip-kernel-tests` skips only the full pytest stage. Per-workload FP32 checks
remain mandatory. The checks use `(atol, rtol) = (0.025, 0.01)` for BF16 and
`(0.05, 0.10)` for FP8, with TF32 disabled in the reference. The earlier CSV did
not include its exact tolerance settings; these values are recorded explicitly
in every new result. The smoke checks are additional to the 242 performance cases.

## Collect results

The output directory contains:

- `SUMMARY.md`, `summary.json`, `raw_results.csv`: aggregate and per-workload
  latency, variability, selected head counts, and reference errors. Summaries
  are marked **PARTIAL** until every selected workload is measured.
- `comparisons/`: configurations, runtime keys, correctness checks, and every
  timing round. All tuned workloads must select a saved configuration normally.
- `profiles/heads/` and optional `profiles/full-group/`: new generated configs.
- `tuning/`: per-candidate raw timings, resource rejections, and per-job profiles.
- `provenance.json`, `environment.json`, `cuda-environment.json`: exact revisions,
  source/data hashes, device, and software versions.
- `commands.jsonl`, `logs/`: commands, wall-clock durations, and complete output.
- `pytest-heads.xml`, `pytest-upstream.xml`, `kernel-tests.json`: full kernel-test
  results. The baseline worktree is preserved as `upstream-checkout/`.

Summaries can be regenerated without a GPU:

```bash
python benchmarks/kernels/ua_h200_repro/run.py \
  --output /work/h200-heads-results --include-full-group --stage summarize
```

Archive this directory and the outer run log after completion. Report in-sample
and held-out results separately, include regressions, and use the matched
full-group control to attribute gains to head splitting. These are kernel
benchmarks; they do not measure end-to-end serving throughput or model quality.

The package can be checked locally without CUDA, but H200 execution and numerical
performance validation must be completed on the reserved GPU.
