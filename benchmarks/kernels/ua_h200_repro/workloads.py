# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frozen workload definitions for the 242-case H200 comparison."""

import json
from pathlib import Path

UPSTREAM = "9b2d6eb3461a28fe0309df343b612149db523a05"
FULL_GROUP_BASE = "f363c5dec3ee3d18f10adcff376dd1be4648a25d"
HEADS_BASE = "44e54eec68ae15d835d7491c778352dcd9e0a279"
ROOT = Path(__file__).resolve().parent


def batches():
    def decode(n, kv):
        return [[1, kv]] * n

    tune = (
        [decode(n, kv) for n in (1, 4, 16, 64, 256) for kv in (1024, 4096, 16384)]
        + [
            [[512, 512]],
            [[512, 512]] * 16,
            [[2048, 2048]],
            [[2048, 2048]] * 4,
            [[8192, 8192]],
            [[2048, 8192]],
            [[2048, 8192]] * 4,
            [[2048, 4096]] + decode(63, 2048),
            [[512, 1024]] + decode(127, 4096),
        ]
        + [decode(n, 8192) for n in (1, 4, 16, 64, 256)]
        + [decode(n, 256) for n in (1, 64)]
        + [
            [[256, 256]] * 4,
            [[1024, 1024]],
            [[1024, 1024]] * 4,
            [[1024, 4096]] * 2,
        ]
    )
    heldout = [decode(n, kv) for n in (2, 8, 32, 128) for kv in (2048, 8192)] + [
        [[1024, 1024]] * 2,
        [[1024, 1024]] * 8,
        [[4096, 4096]] * 2,
        [[1024, 2048]] + decode(31, 8192),
    ]
    light = [
        [[4096, 4096]],
        [[1, k] for k in (1513, 4100, 530, 123, 4803, 434, 3015, 34)],
        [[1, k] for k in (7168, 8192, 12288, 16384)],
    ]
    lengths = (
        1513,
        4100,
        530,
        123,
        4803,
        434,
        3015,
        34,
        256,
        1024,
        768,
        2048,
        192,
        384,
        1280,
        96,
    )
    heavy = [
        [[7168, 7168]],
        [[2048, 2048]] * 4,
        [[8192, 8192]] * 2,
        [[1, k] for k in (lengths * 16)[:248]] + [[256, 256]] * 8,
    ]
    return {"tune": tune, "heldout": heldout, "light": light, "all": light + heavy}


def jobs():
    result = [
        dict(
            id=f"qwen3-{size.lower()}",
            model=f"Qwen3-{size}",
            block=16,
            dtype="bfloat16",
            windows=[0],
            pools=None,
            workload="tune",
            evaluations=["tune", "heldout"],
        )
        for size in ("8B", "32B")
    ]
    for q, kv, windows in (
        (32, 8, [0]),
        (64, 8, [0, 8192]),
        (64, 4, [0, 256]),
        (28, 4, [0]),
    ):
        for block in (16, 64):
            result.append(
                dict(
                    id=f"q{q}-kv{kv}-b{block}-bf16",
                    model=f"q{q}-kv{kv}",
                    block=block,
                    dtype="bfloat16",
                    windows=windows,
                    pools=[2048, 32768],
                    workload="light" if block == 16 else "all",
                    evaluations=["benchmark"],
                )
            )
    result.append(
        dict(
            id="q64-kv8-b64-fp8",
            model="q64-kv8",
            block=64,
            dtype="fp8",
            windows=[0, 8192],
            pools=[2048, 32768],
            workload="all",
            evaluations=["benchmark"],
        )
    )
    return result


def case_count(job, split):
    name = job["workload"] if split == "benchmark" else split
    return len(batches()[name]) * len(job["windows"]) * len(job["pools"] or [None])


def prepare(output):
    models = json.loads((ROOT / "models.json").read_text())
    for name, config in models.items():
        path = output / "inputs/models" / name / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2) + "\n")
    for name, value in batches().items():
        path = output / "inputs" / f"{name}.json"
        path.write_text(json.dumps(value, indent=2) + "\n")


def tuner_arguments(job, split, args):
    name = job["workload"] if split == "benchmark" else split
    result = [
        "--model",
        str(args.output / "inputs/models" / job["model"]),
        "--workloads",
        str(args.output / "inputs" / f"{name}.json"),
        "--device",
        args.device,
        "--tp-size",
        "1",
        "--seed",
        str(args.seed),
        "--dtype",
        job["dtype"],
        "--block-size",
        str(job["block"]),
        "--sliding-window",
        *map(str, job["windows"]),
        "--num-segments",
        str(args.num_segments),
        "--q-layout",
        "qkv",
        "--kv-layout",
        "interleaved",
        "--num-rounds",
        str(args.tune_rounds),
        "--warmup-ms",
        "10",
        "--rep-ms",
        "50",
    ]
    if job["pools"]:
        result += ["--num-blocks", *map(str, job["pools"])]
    return result
