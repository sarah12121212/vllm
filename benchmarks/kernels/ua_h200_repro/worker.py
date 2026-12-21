# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run one tuning or comparison job in an isolated CUDA process."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
from timing import benchmark_callable
from workloads import jobs, tuner_arguments

SOURCE = Path(
    os.environ.get("UA_H200_SOURCE", Path(__file__).resolve().parents[3])
).resolve()
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / "benchmarks/kernels"))
import tune_unified_attention as tuner  # noqa: E402
from vllm.v1.attention.ops import triton_unified_attention_config as runtime  # noqa: E402


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def reference_attention(inputs, case):
    """Compute paged causal GQA in FP32, bounding the query-side workspace."""
    heads, kvheads, dim = (case[k] for k in ("q_heads", "kv_heads", "head_size"))
    group = heads // kvheads
    device = inputs["q"].device
    result = torch.empty(inputs["q"].shape, dtype=torch.float32, device=device)
    query_start = 0
    for sequence, (qlen, kvlen) in enumerate(zip(case["query_lens"], case["kv_lens"])):
        count = math.ceil(kvlen / case["block_size"])
        indices = inputs["block_table"][sequence, :count].long()

        def gather(cache, indices=indices, kvlen=kvlen):
            source = cache.view(torch.uint8) if cache.element_size() == 1 else cache
            selected = source.index_select(0, indices)
            if cache.element_size() == 1:
                selected = selected.view(cache.dtype)
            return selected.reshape(-1, kvheads, dim)[:kvlen].float()

        key = gather(inputs["k"]).permute(1, 2, 0)[:, None]
        value = gather(inputs["v"]).permute(1, 0, 2)[:, None]
        positions = torch.arange(kvlen, device=device)
        for start in range(0, qlen, 128):
            end = min(start + 128, qlen)
            query = inputs["q"][query_start + start : query_start + end].float()
            query = query.reshape(end - start, kvheads, group, dim).permute(1, 2, 0, 3)
            scores = torch.matmul(query, key).mul_(inputs["softmax_scale"])
            if case["softcap"]:
                scores = case["softcap"] * torch.tanh(scores / case["softcap"])
            query_positions = kvlen - qlen + torch.arange(start, end, device=device)
            mask = positions[None, :] <= query_positions[:, None]
            if case["sliding_window"]:
                mask &= (query_positions[:, None] - positions[None, :]) < case[
                    "sliding_window"
                ]
            scores.masked_fill_(~mask[None, None], float("-inf"))
            output = torch.matmul(torch.softmax(scores, dim=-1), value)
            result[query_start + start : query_start + end] = output.permute(
                2, 0, 1, 3
            ).reshape(end - start, heads, dim)
        query_start += qlen
    return result


def check_output(actual, expected, case):
    atol, rtol = (0.05, 0.10) if case["dtype"].startswith("float8") else (0.025, 0.01)
    maximum = 0.0
    for start in range(0, actual.shape[0], 512):
        a, b = actual[start : start + 512].float(), expected[start : start + 512]
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
        maximum = max(maximum, (a - b).abs().max().item())
    return {"passed": True, "atol": atol, "rtol": rtol, "max_abs_error": maximum}


def candidate_configs(args, key, device):
    configs = tuner.candidate_configs(
        key[0], key[1].is_3d if args.full_group_only else key[1]
    )
    workload = () if args.full_group_only else (key[1],)
    for config in configs:
        if (
            not args.full_group_only
            and args.mode == "full-group"
            and config["heads_per_program"] != "MAX"
        ):
            continue
        if runtime.validate_config(
            runtime.AttentionConfig(**config), key[0], device.type, *workload
        ):
            yield config


def tune(args, job, device):
    native = tuner.parse_args(tuner_arguments(job, job["workload"], args))
    cases = tuner.model_workloads(native)
    folder = args.output / "tuning" / args.mode / job["id"]
    completed = folder / "complete.json"
    if completed.exists():
        if not args.resume:
            raise FileExistsError(
                f"Use --resume or a new output directory: {completed}"
            )
        saved = json.loads(completed.read_text())
        for name, digest in saved["profile_sha256"].items():
            if (
                hashlib.sha256((folder / "profiles" / name).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError(f"Completed profile changed: {folder / name}")
        return
    tuner.benchmark_callable = benchmark_callable
    grouped = defaultdict(list)
    for index, case in enumerate(cases):
        path = folder / "cases" / f"{case['id']}.json"
        row = json.loads(path.read_text()) if path.exists() and args.resume else None
        if row and row.get("complete"):
            if row["case"] != case:
                raise ValueError(f"Workload changed: {path}")
            key = (
                runtime.AttentionStaticKey(**row["static"]),
                runtime.AttentionDynamicKey(**row["workload"]),
            )
        else:
            started = time.perf_counter()
            inputs = tuner.allocate_case(case, device, args.seed + index)
            key = tuner.attention_key(inputs)
            options = [
                {
                    "id": tuner.config_id(c),
                    "config": c,
                    "status": "pending",
                    "samples_ms": [],
                }
                for c in candidate_configs(args, key, device)
            ]
            row = {
                "id": case["id"],
                "case": case,
                "static": asdict(key[0]),
                "workload": asdict(key[1]),
                "options": options,
                "complete": False,
            }
            write(path, row)
            print(
                f"TUNING {args.mode} {job['id']} {index + 1}/{len(cases)}: "
                f"{len(options)} candidates, {args.tune_rounds} rounds",
                flush=True,
            )
            tuner.time_options(
                options,
                inputs,
                device,
                args.seed + index,
                num_rounds=args.tune_rounds,
                warmup_ms=10,
                rep_ms=50,
            )
            tuner.choose_key([row])
            row.update(complete=True, seconds=time.perf_counter() - started)
            write(path, row)
            del inputs
        grouped[key].append(row)
        print(f"TUNED {args.mode} {job['id']} {index + 1}/{len(cases)}", flush=True)
    winners = {key: tuner.choose_key(rows)["config"] for key, rows in grouped.items()}
    exported = tuner.save_configs(
        winners, tuner.get_profile_identity(device), folder / "profiles"
    )
    write(
        completed,
        {
            "complete": True,
            "cases": len(cases),
            **exported,
            "profile_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (folder / "profiles").glob("*.json")
            },
        },
    )


def load_baseline(output):
    for name in ("ua_h200_baseline_helpers", "ua_h200_baseline"):
        path = output / "baseline" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.unified_attention


def context(mode):
    return runtime.override_config(None) if mode == "heuristic" else nullcontext()


def select_folder(args, mode):
    folder = "full-group" if args.full_group_only or mode == "full_group" else "heads"
    os.environ["VLLM_TUNED_CONFIG_FOLDER"] = str(args.output / "profiles" / folder)
    runtime.clear_profile_cache()


def compare(args, job, device):
    baseline = load_baseline(args.output)
    modes = ["main", "heuristic", "tuned"]
    if args.include_full_group:
        modes.append("full_group")
    for split in job["evaluations"]:
        path = args.output / "comparisons" / f"{job['id']}-{split}.json"
        result = (
            json.loads(path.read_text())
            if path.exists() and args.resume
            else {
                "job": job,
                "split": split,
                "rounds": args.benchmark_rounds,
                "rows": [],
                "complete": False,
            }
        )
        if path.exists() and not args.resume:
            raise FileExistsError(f"Use --resume or a new output directory: {path}")
        if result["complete"]:
            continue
        native = tuner.parse_args(tuner_arguments(job, split, args))
        cases = tuner.model_workloads(native)
        write(path, result)
        for index, case in enumerate(cases):
            if index < len(result["rows"]):
                if result["rows"][index]["case"] != case:
                    raise ValueError("Cannot resume with changed workload definitions")
                continue
            result["current_case"] = case["id"]
            write(path, result)
            print(f"CHECKING {job['id']} {split} {case['id']}", flush=True)
            inputs = tuner.allocate_case(case, device, args.seed + index)
            key = tuner.attention_key(inputs)
            if key[0].use_td:
                raise ValueError("The reproduced H200 protocol requires pointer loads")
            expected = reference_attention(inputs, case)
            correctness, configs = {}, {}
            for mode in modes:
                select_folder(args, mode)
                fn = baseline if mode == "main" else tuner.unified_attention
                observed, resolve = [], runtime.resolve_config

                def trace(*values, _resolve=resolve, _observed=observed, **kwargs):
                    config = _resolve(*values, **kwargs)
                    _observed.append(config)
                    return config

                try:
                    runtime.resolve_config = trace
                    with context(mode):
                        fn(**inputs)
                    torch.accelerator.synchronize(device)
                finally:
                    runtime.resolve_config = resolve
                if mode in ("tuned", "full_group"):
                    if len(observed) != 1 or observed[0] is None:
                        raise RuntimeError(
                            f"Saved configuration missing: {job['id']} {case['id']}"
                        )
                    config = observed[0]
                    if (
                        mode == "full_group"
                        and config.get_heads_per_program(key[0].num_queries_per_kv)
                        != key[0].num_queries_per_kv
                    ):
                        raise ValueError(
                            "The full-group control selected a split group"
                        )
                    configs[mode] = asdict(config)
                if mode == "heuristic" and observed != [None]:
                    raise RuntimeError("Heuristic control did not bypass saved configs")
                correctness[mode] = check_output(inputs["out"], expected, case)
            del expected
            samples = {mode: [] for mode in modes}
            orders = []
            for round_index in range(args.benchmark_rounds):
                offset = round_index % len(modes)
                order = modes[offset:] + modes[:offset]
                if round_index % 2:
                    order = order[::-1]
                orders.append(order)
                for mode in order:
                    select_folder(args, mode)
                    fn = baseline if mode == "main" else tuner.unified_attention
                    with context(mode):
                        samples[mode].append(
                            benchmark_callable(partial(fn, **inputs), device)
                        )
            row = {
                "id": case["id"],
                "case": case,
                "seed": args.seed + index,
                "key": {"static": asdict(key[0]), "workload": asdict(key[1])},
                "configs": configs,
                "correctness": correctness,
                "samples_ms": samples,
                "orders": orders,
                "median_us": {
                    mode: statistics.median(values) * 1000
                    for mode, values in samples.items()
                },
            }
            result["rows"].append(row)
            write(path, result)
            print(
                f"MEASURED {job['id']} {split} {index + 1}/{len(cases)} "
                f"heads={configs['tuned'].get('heads_per_program', 'MAX')} "
                f"{row['median_us']}",
                flush=True,
            )
            del inputs
        result["complete"] = True
        write(path, result)


def smoke(args, device):
    template = jobs()[0]
    native = tuner.parse_args(tuner_arguments(template, "tune", args))
    base = tuner.model_workloads(native)[0]
    checks = []
    for dtype, heads, qlen in (
        ("bfloat16", 28, 64),
        ("float8_e4m3fn", 32, 64),
        ("bfloat16", 32, 4),
    ):
        case = dict(
            base,
            batch=2,
            query_lens=[qlen] * 2,
            kv_lens=[1024] * 2,
            q_heads=heads,
            kv_heads=4,
            dtype=dtype,
            out_dtype="bfloat16",
            q_layout="qkv",
            kv_layout="interleaved",
        )
        inputs = tuner.allocate_case(case, device, args.seed)
        key = tuner.attention_key(inputs)
        heads = (
            {}
            if args.full_group_only
            else {"heads_per_program": "MAX" if key[1].is_3d else 1}
        )
        config = runtime.AttentionConfig(
            block_m=64, tile_size=64, num_warps=4, num_stages=2, **heads
        )
        with runtime.override_config(config):
            tuner.unified_attention(**inputs)
        checked = check_output(inputs["out"], reference_attention(inputs, case), case)
        checks.append(
            {
                "dtype": dtype,
                "q_heads": heads,
                "query_len": qlen,
                "is_3d": key[1].is_3d,
                "config": asdict(config),
                **checked,
            }
        )
        del inputs
    write(args.output / "smoke.json", {"passed": True, "checks": checks})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("smoke", "tune", "compare"), required=True)
    parser.add_argument("--job")
    parser.add_argument("--mode", choices=("heads", "full-group"), default="heads")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tune-rounds", type=int, default=3)
    parser.add_argument("--benchmark-rounds", type=int, default=5)
    parser.add_argument("--num-segments", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-full-group", action="store_true")
    parser.add_argument("--full-group-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    device = torch.device(args.device)
    if device.type != "cuda" or torch.version.hip or not torch.cuda.is_available():
        parser.error("Use an NVIDIA CUDA environment; this worker requires a CUDA GPU")
    torch.accelerator.set_device_index(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    expected_root = SOURCE
    if (
        Path(tuner.__file__).resolve()
        != expected_root / "benchmarks/kernels/tune_unified_attention.py"
    ):
        raise RuntimeError("Imported the tuner from another checkout")
    if not Path(runtime.__file__).resolve().is_relative_to(expected_root):
        raise RuntimeError("Imported the config module from another checkout")
    environment = {
        "device": torch.cuda.get_device_name(device),
        "memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version,
        "tuner": tuner.__file__,
        "runtime": runtime.__file__,
        "pointer_loads": True,
        "reference_tf32": False,
    }
    environment_path = args.output / "cuda-environment.json"
    if (
        environment_path.exists()
        and json.loads(environment_path.read_text()) != environment
    ):
        raise ValueError("CUDA environment changed; use a new output directory")
    write(environment_path, environment)
    job = next((j for j in jobs() if j["id"] == args.job), None)
    if args.stage != "smoke" and job is None:
        parser.error("A valid --job is required")
    if args.stage == "smoke":
        smoke(args, device)
    elif args.stage == "tune":
        tune(args, job, device)
    else:
        compare(args, job, device)


if __name__ == "__main__":
    main()
