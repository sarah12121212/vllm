# H200 short-prompt TTFT investigation

Follow-up to the [original Qwen3-8B serving run](../20261217T223123Z-serving/SUMMARY.md).
The original short-prompt TTFT was 44.28 ms upstream, 55.04 ms without profiles,
and 52.91 ms tuned (median of three per-run means). This audit used only physical
GPU 0 (H200), the same pinned upstream (`9b2d6eb346`) and implementation
(`f363c5dec3`), and the same model revision and serving configuration.

## Serving replays

The replay used 128 input tokens, 256 output tokens, concurrency 4, and 64
measured requests per arm, plus two benchmark warm-ups. Upstream and
implementation runs used matching seeds. The table shows client means and
server histogram deltas, in milliseconds. Server deltas include the two
warm-up requests; the client means do not.

| Experiment and arm | Client TTFT | Server TTFT | Scheduled to first token | Server queue | Client TPOT |
| --- | ---: | ---: | ---: | ---: | ---: |
| ABBA upstream (2 runs) | 52.58 | 43.76 | 22.65 | 0.029 | 5.159 |
| ABBA no-profile (2 runs) | 56.85 | 49.07 | 25.33 | 0.029 | 5.160 |
| Dispatch ablation, bypassed (2 runs) | 56.95 | 48.31 | 25.37 | ~0.03 | |
| Dispatch ablation, enabled (2 runs) | 56.65 | 47.73 | 25.13 | ~0.03 | |
| Warm-cache upstream | 54.69 | 46.79 | 23.32 | 0.045 | 5.165 |
| Warm-cache tuned | 63.16 | 54.16 | 28.14 | 0.047 | 5.179 |

The ablation kept the modified source and an empty profiles directory in both
arms, bypassing key construction, eligibility, and lookup in one arm. The
matched-seed TTFT differences changed direction, so the ablation did not
identify dispatch as the cause. The captured attention kernels were within
1.21% of upstream with no profile, and 18.1-35.9% faster with tuning across
seven captured shapes. All kernel output comparisons passed.

In the warm-cache pair, the median model step for a lone 128-token prefill was
19.07 ms upstream and 24.14 ms tuned. A four-request decode step stayed at
about 5.17 ms. Iteration time is CUDA-event elapsed time across the worker step,
not the sum of GPU kernel durations; it can include gaps waiting for launches.
Some diagnostic runs had 414-737 ms tuned prefill steps alongside fresh
Triton compilation. Reusing the cache at its original path removed those
large spikes, but not the smaller TTFT gap. The original measured tuned
requests never exceeded 74 ms TTFT.

## CPU and GPU timelines

The isolated concurrency-1 check used 128 input tokens and one output token.
The unprofiled median model step was 17.91 ms upstream and 18.10 ms tuned; it
did not reproduce the larger gap. The profiler itself increased step time.

The short concurrency-4 traces contain one matched step with 384 prefill
tokens and one decode token. All times are in milliseconds:

| Variant | First-to-last GPU activity | GPU busy | GPU idle before the next launch |
| --- | ---: | ---: | ---: |
| Upstream | 26.52 | 9.87 | 14.71 |
| Tuned | 27.49 | 9.77 | 15.89 |

GPU busy time is the union of the activity intervals assigned to the step by
CUDA launch correlation ID. The last column counts device idle intervals up
to the next launch submission, and is a subset of device idle time. These
traces point to host launch gaps in that mixed step, but one matched step per
arm does not explain the full 8.47 ms client TTFT gap in the warm-cache replay.

## Artifacts

- [Serving replays](serving-replays.json.gz): run plans, server phase metrics,
  and per-request timing arrays. `queue_times` is the client semaphore wait,
  not the server queue histogram. `cache-confirm` reused the Triton cache at
  its original path; `warm-iterations` is a diagnostic attempt with a relocated
  cache that still had compilation spikes.
- [CUDA-event iterations](iteration-timings.json.gz): timings for each logged
  step, including prefill and decode batch counts.
- [Attention kernel timings](kernel-timings.json): seven captured shapes and
  three timing samples per variant, in microseconds.
- [Single-request timings](single-request-timings.json) and Chrome traces
  ([upstream](single-upstream.pt.trace.json.gz), [tuned](single-tuned.pt.trace.json.gz)).
- Concurrency-4 Chrome traces ([upstream](concurrent-upstream.pt.trace.json.gz),
  [tuned](concurrent-tuned.pt.trace.json.gz)). Load the decompressed traces in
  Perfetto. Timing events are unchanged; local hostname and filename metadata
  were removed. Generated responses and server logs are not included.