# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph timer from the original H200 experiment; no cache flushing."""

import math
import time

import torch


def benchmark_callable(fn, device, warmup_ms=10, rep_ms=50):
    if warmup_ms != 10 or rep_ms != 50:
        raise ValueError("The reproduced protocol uses 10 ms warmup and 50 ms timing")
    backend = getattr(torch, device.type)
    started = time.perf_counter_ns()
    fn()
    backend.synchronize(device)
    eager_ms = max((time.perf_counter_ns() - started) / 1e6, 1e-6)
    slow = eager_ms >= 25
    if slow:
        calls = max(1, min(10, int(rep_ms / eager_ms)))
        warmup_replays = max(1, min(10000, math.ceil(warmup_ms / (calls * eager_ms))))
    else:
        for _ in range(4):
            fn()
        backend.synchronize(device)
        eager_ms = max((time.perf_counter_ns() - started) / 5e6, 1e-6)
        calls, warmup_replays = 10, 5
    graph = backend.CUDAGraph()
    try:
        with backend.graph(graph):
            for _ in range(calls):
                fn()
        for _ in range(warmup_replays):
            graph.replay()
        backend.synchronize(device)
        start, end = (
            backend.Event(enable_timing=True),
            backend.Event(enable_timing=True),
        )

        def batch(repeats):
            backend.synchronize(device)
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            backend.synchronize(device)
            event_ms = start.elapsed_time(end)
            if not math.isfinite(event_ms) or event_ms <= 0:
                raise RuntimeError(f"Invalid graph latency {event_ms}")
            return event_ms

        probe = 1 if slow else max(1, min(20, math.ceil(rep_ms / (calls * eager_ms))))
        estimate = batch(probe) / probe
        repeats = max(1, min(10000, math.ceil(rep_ms / estimate)))
        return batch(repeats) / (repeats * calls)
    finally:
        graph.reset()
