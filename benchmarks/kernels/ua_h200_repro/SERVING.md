# H200 full-group serving comparison

This Codex-prepared runner automatically tunes Qwen3-8B BF16 attention, then runs
`vllm bench serve` against upstream, heuristics without profiles, and loaded
profiles. It uses full query-head groups throughout. CUDA execution still needs
validation on the reserved H200; local checks cover planning and orchestration.

The temporary branch also contains the older heads-per-program experiment.
`serve.py` independently checks out the full-group implementation at
`f363c5dec3ee3d18f10adcff376dd1be4648a25d` and upstream at
`9b2d6eb3461a28fe0309df343b612149db523a05`, so its results can support the first PR.
It does not use the heads-per-program kernel or its configurations.

## Run

Use one free H200 and a CUDA vLLM environment compatible with those revisions,
with NVIDIA Triton and Python 3.14.4+ or 3.13.13+. Model weights are required:
the runner downloads `Qwen/Qwen3-8B` at revision
`b968826d9c46dd6066d109eabc6255188de91218` into the specified Hugging Face cache.
Allow room for roughly 16 GB of weights plus compilation caches and results.

```bash
git clone --branch ua-offline-heads-h200-repro-20261210 \
  https://github.com/sarah12121212/vllm.git vllm-h200
cd vllm-h200
```

Use the active CUDA environment's Python for the following commands. Preview the
plan without downloading weights, creating worktrees, or importing PyTorch:

```bash
python benchmarks/kernels/ua_h200_repro/serve.py \
  --output /work/h200-serving --model-cache /work/hf-cache
```

Run the complete pipeline in the background:

```bash
nohup python -u benchmarks/kernels/ua_h200_repro/serve.py \
  --output /work/h200-serving --model-cache /work/hf-cache \
  --execute --resume > /work/h200-serving.log 2>&1 &
tail -f /work/h200-serving.log
```

`--device cuda:1` selects the second GPU in the caller's visible-device list.
All child processes see only that selected GPU. The server uses port 18082;
`--port` changes it. No remote workflows or uploads are launched.

## Pipeline and settings

1. Probe the actual serving inputs and graph-capture keys in an untimed server.
2. Tune matching synthetic inputs with weights resident in a warmed worker.
   Up to three examples per captured key sample low, middle, and high KV work.
   The native tuner searches full-group configurations for three shuffled rounds,
   with 10 ms warmup and 50 ms measurement budgets. Winning configurations and
   heuristics are checked against a causal FP32 attention reference.
3. Verify that the serving workloads and captured decode graphs load profiles.
   Missing profiles or unsupported layouts stop the run before reported timings.
4. Benchmark the three variants in rotating order, restarting each server per
   round, without diagnostic hooks. Write raw results and summary tables.

| Family | Input/output tokens | Concurrency |
| --- | --- | ---: |
| Prefill-heavy | 4096 / 64 | 1 |
| Decode-heavy | 128 / 256 | 4 |
| Mixed | 128–4096 / 64 or 256 | 4 |

Defaults: three rounds, 64 timed requests and two warmups per benchmark:
27 benchmark runs and 1,728 timed requests, plus probing/coverage using the same
request counts and workload families.
All variants use TP 1, BF16 weights and KV, `TRITON_ATTN`, pointer loads,
KV block size 16, an 8 GiB KV pool, a 6144-token model limit, four maximum
sequences, a 4096-token batching budget, graph sizes 1/2/4, and disabled prefix
caching. The workload families are used in tuning and evaluation; none is held out.

`--tune-rounds`, `--warmup-ms`, `--rep-ms`, `--rounds`, and `--num-prompts` are
configurable. Keep options identical when resuming. Completed stages and valid
benchmark outputs are reused; unfinished tuning cases are restarted. Use a fresh
output directory after changing code, software versions, or settings.

## Outputs

- `SUMMARY.md`, `summary.json`: upstream → tuned values, improvements, individual
  rounds, and variability for request/output throughput, TTFT, and TPOT.
- `results/`, `sanity/`, `logs/`, `commands.jsonl`: raw outputs, basic answer checks,
  exact server/client commands, CUDA device details, driver output, and failures.
- `profiles/`, `tuning/`, `workloads.json`, `coverage.json`: selected configurations,
  candidate timings, FP32 comparisons, observed workloads, and profile-hit checks.
- `plan.json`, `execution.json`, `environment.json`: pinned source/model revisions,
  runner hashes, Python/package versions, and execution settings.

To run only a later stage, add `--stage coverage` or `--stage benchmark` with
`--execute --resume` and the original options. Regenerate summaries without a GPU:

```bash
python benchmarks/kernels/ua_h200_repro/serve.py \
  --output /work/h200-serving --stage summarize
```

Collect the results and outer log, excluding weights and source worktrees:

```bash
tar -C /work --exclude=h200-serving/source --exclude=h200-serving/upstream \
  --exclude=h200-serving/model-cache -czf /work/h200-serving-results.tar.gz \
  h200-serving h200-serving.log
```

The synthetic FP32 comparisons and basic answer checks do not establish broader
model quality.
