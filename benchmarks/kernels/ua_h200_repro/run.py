# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune and compare full-group or heads-per-program attention on H200."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from workloads import (
    FULL_GROUP_BASE,
    HEADS_BASE,
    ROOT,
    UPSTREAM,
    case_count,
    jobs,
    prepare,
)

CHECKOUT = ROOT.parents[2]
SOURCES = (
    "benchmarks/kernels/tune_unified_attention.py",
    "vllm/v1/attention/ops/triton_unified_attention.py",
    "vllm/v1/attention/ops/triton_unified_attention_config.py",
    "vllm/v1/attention/ops/triton_attention_helpers.py",
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def git(*args):
    return subprocess.check_output(["git", "-C", str(CHECKOUT), *args], text=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_checkout(args):
    return args.output / "source-checkout" if args.full_group_only else CHECKOUT


def pinned_checkout(path, revision):
    if not path.exists():
        subprocess.run(
            [
                "git",
                "-C",
                str(CHECKOUT),
                "worktree",
                "add",
                "--detach",
                str(path),
                revision,
            ],
            check=True,
        )
    actual = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain"], text=True
    )
    if actual != revision or dirty:
        raise ValueError(f"Unexpected revision or changes in {path}")


def provenance(args, selected):
    implementation = FULL_GROUP_BASE if args.full_group_only else HEADS_BASE
    return {
        "checkout_revision": git("rev-parse", "HEAD").strip(),
        "implementation_revision": implementation,
        "full_head_groups": args.full_group_only,
        "upstream_baseline": UPSTREAM,
        "source_sha256": {
            name: hashlib.sha256(
                git("show", f"{implementation}:{name}").encode()
            ).hexdigest()
            for name in SOURCES
        },
        "runner_sha256": {
            p.name: sha(p)
            for p in sorted(ROOT.iterdir())
            if p.suffix in (".py", ".json")
        },
        "jobs": [job["id"] for job in selected],
        "device": args.device,
        "seed": args.seed,
        "tune_rounds": args.tune_rounds,
        "benchmark_rounds": args.benchmark_rounds,
        "num_segments": args.num_segments,
        "pointer_loads": True,
        "include_full_group": args.include_full_group,
        "e2e_environment": str(args.e2e_results) if args.e2e_results else None,
        "e2e_environment_sha256": sha(args.e2e_results / "environment.json")
        if args.e2e_results
        else None,
        "tune_cases": sum(case_count(j, j["workload"]) for j in selected),
        "evaluation_cases": sum(
            case_count(j, s) for j in selected for s in j["evaluations"]
        ),
        "timing": "Original graph replay; no cache flush; 50 ms measurement target",
    }


def initialize(args, selected):
    args.output.mkdir(parents=True, exist_ok=True)
    if args.full_group_only:
        pinned_checkout(source_checkout(args), FULL_GROUP_BASE)
    else:
        if git("diff", "HEAD", "--", *SOURCES):
            raise RuntimeError(
                "Commit or revert runtime/tuner changes before measuring"
            )
        if git("diff", HEADS_BASE, "HEAD", "--", *SOURCES):
            raise RuntimeError(
                "This reproduction branch must preserve the pinned kernel"
            )
    record = provenance(args, selected)
    path = args.output / "provenance.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Output provenance differs: use a new output directory")
    write(path, record)
    prepare(args.output)
    folder = args.output / "baseline"
    folder.mkdir(exist_ok=True)
    for original, renamed in (
        ("triton_attention_helpers", "ua_h200_baseline_helpers"),
        ("triton_unified_attention", "ua_h200_baseline"),
    ):
        source = git("show", f"{UPSTREAM}:vllm/v1/attention/ops/{original}.py")
        if original == "triton_unified_attention":
            old = "from vllm.v1.attention.ops.triton_attention_helpers import "
            assert old in source
            source = source.replace(old, "from ua_h200_baseline_helpers import ")
        (folder / f"{renamed}.py").write_text(source)
    environment = {"python": sys.version, "packages": {}}
    for name in (
        "torch",
        "triton",
        "vllm",
        "transformers",
        "huggingface_hub",
        "pytest",
    ):
        try:
            environment["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            environment["packages"][name] = None
    try:
        p = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        environment["nvidia_smi"] = p.stdout + p.stderr
    except FileNotFoundError:
        environment["nvidia_smi"] = "nvidia-smi not found"
    environment_path = args.output / "environment.json"
    if environment_path.exists():
        previous = json.loads(environment_path.read_text())
        if any(previous[k] != environment[k] for k in ("python", "packages")):
            raise ValueError("Software versions changed; use a new output directory")
    else:
        write(environment_path, environment)
    if args.e2e_results:
        earlier = json.loads((args.e2e_results / "environment.json").read_text())
        matches = {"python": earlier["python"] == environment["python"]}
        matches.update(
            {
                name: earlier["packages"][name] == environment["packages"][name]
                for name in (
                    "torch",
                    "triton",
                    "vllm",
                    "transformers",
                    "huggingface_hub",
                )
            }
        )
        write(args.output / "e2e-environment-check.json", matches)
        if not all(matches.values()):
            raise ValueError(f"Environment differs from the E2E run: {matches}")
        plan = json.loads((args.e2e_results / "plan.json").read_text())
        if (plan["source_revision"], plan["baseline_revision"]) != (
            FULL_GROUP_BASE,
            UPSTREAM,
        ):
            raise ValueError("E2E and kernel runs must use the same source revisions")


def merge_profiles(args, selected, mode):
    merged, replacements = {}, []
    for job in selected:
        folder = args.output / "tuning" / mode / job["id"]
        if not (folder / "complete.json").exists():
            raise RuntimeError(f"Tuning job incomplete: {folder}")
        completed = json.loads((folder / "complete.json").read_text())
        for name, digest in completed["profile_sha256"].items():
            if sha(folder / "profiles" / name) != digest:
                raise ValueError(f"Completed profile changed: {folder / name}")
        paths = sorted((folder / "profiles").glob("*.json"))
        if not paths:
            raise RuntimeError(f"No profiles: {folder}")
        for path in paths:
            profile = json.loads(path.read_text())
            identity = {k: v for k, v in profile.items() if k != "entries"}
            previous = merged.setdefault(path.name, {**identity, "entries": {}})
            if {k: v for k, v in previous.items() if k != "entries"} != identity:
                raise ValueError(f"Profile identity mismatch: {path}")
            for entry in profile["entries"]:
                key = json.dumps(entry["key"], sort_keys=True)
                if key in previous["entries"]:
                    replacements.append(
                        {
                            "profile": path.name,
                            "key": entry["key"],
                            "kept_from": job["id"],
                        }
                    )
                previous["entries"][key] = entry
    destination = args.output / "profiles" / mode
    destination.mkdir(parents=True, exist_ok=True)
    if {p.name for p in destination.glob("*.json")} - merged.keys():
        raise ValueError(f"Unexpected old profiles in {destination}")
    for name, profile in merged.items():
        write(
            destination / name,
            {**profile, "entries": list(profile["entries"].values())},
        )
    write(
        args.output / f"profile-merge-{mode}.json",
        {
            "order": [j["id"] for j in selected],
            "replacements": replacements,
            "sha256": {p.name: sha(p) for p in sorted(destination.glob("*.json"))},
        },
    )


def run_command(args, label, command, *, cwd=CHECKOUT, check=True, extra_env=None):
    print(shlex.join(map(str, command)), flush=True)
    env = os.environ.copy()
    env.update(VLLM_TRITON_USE_TD="0", PYTHONUNBUFFERED="1")
    env["UA_H200_SOURCE"] = str(source_checkout(args))
    env["PYTHONPATH"] = os.pathsep.join(
        [str(cwd), str(source_checkout(args)), str(CHECKOUT), env.get("PYTHONPATH", "")]
    )
    if extra_env:
        env.update(extra_env)
    record = {
        "label": label,
        "command": list(map(str, command)),
        "cwd": str(cwd),
        "started_utc": datetime.now(UTC).isoformat(),
    }
    started = time.perf_counter()
    log = args.output / "logs" / f"{label}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as stream:
        stream.write(f"\n{record['started_utc']} {shlex.join(record['command'])}\n")
        stream.flush()
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    record.update(returncode=code, seconds=time.perf_counter() - started)
    with (args.output / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    if code and check:
        raise RuntimeError(f"{label} failed ({code}); see {log}")
    return code


def worker_command(args, stage):
    command = [
        sys.executable,
        str(ROOT / "worker.py"),
        "--stage",
        stage,
        "--output",
        str(args.output),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--tune-rounds",
        str(args.tune_rounds),
        "--benchmark-rounds",
        str(args.benchmark_rounds),
        "--num-segments",
        str(args.num_segments),
    ]
    if args.resume:
        command.append("--resume")
    if args.include_full_group:
        command.append("--include-full-group")
    if args.full_group_only:
        command.append("--full-group-only")
    return command


def kernel_tests(args):
    baseline = args.output / "upstream-checkout"
    pinned_checkout(baseline, UPSTREAM)
    results = {}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    index = int(args.device.split(":")[-1])
    selected_gpu = visible.split(",")[index] if visible else str(index)
    implementation = "implementation" if args.full_group_only else "heads"
    for name, checkout in (
        (implementation, source_checkout(args)),
        ("upstream", baseline),
    ):
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rf",
            "tests/kernels/attention/test_triton_unified_attention.py",
            f"--junitxml={args.output / f'pytest-{name}.xml'}",
        ]
        results[name] = run_command(
            args,
            f"pytest-{name}",
            command,
            cwd=checkout,
            check=False,
            extra_env={
                "CUDA_VISIBLE_DEVICES": selected_gpu,
                "VLLM_TUNED_CONFIG_FOLDER": str(args.output / "empty-profiles"),
            },
        )
    write(args.output / "kernel-tests.json", results)
    if any(results.values()):
        raise RuntimeError(
            "Kernel tests failed; inspect both pytest logs and XML files"
        )


def summarize(args, selected):
    records, incomplete = [], []
    for job in selected:
        for split in job["evaluations"]:
            path = args.output / "comparisons" / f"{job['id']}-{split}.json"
            if not path.exists():
                incomplete.append(path.name)
                continue
            result = json.loads(path.read_text())
            if not result["complete"]:
                incomplete.append(path.name)
            for row in result["rows"]:
                case, key = row["case"], row["key"]["workload"]
                config, times = row["configs"]["tuned"], row["median_us"]
                label = (
                    "Qwen3, tuning set"
                    if split == "tune"
                    else "Qwen3, unseen workloads"
                    if split == "heldout"
                    else "Benchmark workloads, FP8"
                    if job["dtype"] == "fp8"
                    else "Benchmark workloads, BF16"
                )

                def cv(mode, samples_by_mode=row["samples_ms"]):
                    samples = samples_by_mode[mode]
                    return statistics.pstdev(samples) / statistics.mean(samples) * 100

                record = {
                    "set": label,
                    "model": job["model"]
                    if split != "benchmark"
                    else f"{case['q_heads']}q/{case['kv_heads']}kv",
                    "id": case["id"],
                    "G": case["q_heads"] // case["kv_heads"],
                    "block": case["block_size"],
                    "dtype": "fp8" if job["dtype"] == "fp8" else "bf16",
                    "window": case["sliding_window"] or "-",
                    "num_blocks": case.get("num_blocks", "auto"),
                    "seqs": case["batch"],
                    "q_tokens": sum(case["query_lens"]),
                    "max_q": max(case["query_lens"]),
                    "max_kv": max(case["kv_lens"]),
                    "path": "3D" if key["is_3d"] else "2D",
                    "main_us": times["main"],
                    "heur_us": times["heuristic"],
                    "tuned_us": times["tuned"],
                    "tuned_vs_main": times["tuned"] / times["main"],
                    "cv_main_pct": cv("main"),
                    "cv_tuned_pct": cv("tuned"),
                    "BLOCK_M": config["block_m"],
                    "TILE": config["tile_size"],
                    "warps": config["num_warps"],
                    "stages": config["num_stages"],
                    "err_main": row["correctness"]["main"]["max_abs_error"],
                    "err_tuned": row["correctness"]["tuned"]["max_abs_error"],
                    "pass": all(c["passed"] for c in row["correctness"].values()),
                }
                if not args.full_group_only:
                    record["heads_per_program"] = config["heads_per_program"]
                if "full_group" in times:
                    record.update(
                        full_group_us=times["full_group"],
                        tuned_vs_full_group=times["tuned"] / times["full_group"],
                    )
                records.append(record)
    expected = sum(case_count(j, s) for j in selected for s in j["evaluations"])
    complete = not incomplete and len(records) == expected
    summary = {
        "complete": complete,
        "workloads": len(records),
        "expected": expected,
        "incomplete": incomplete,
        "full_head_groups": args.full_group_only,
        "smaller_head_groups": sum(
            r.get("heads_per_program", "MAX") != "MAX"
            and r["heads_per_program"] < r["G"]
            for r in records
        ),
        "groups": {},
        "kernel_tests": json.loads((args.output / "kernel-tests.json").read_text())
        if (args.output / "kernel-tests.json").exists()
        else None,
    }
    lines = [
        "# H200 full-group offline tuning results"
        if args.full_group_only
        else "# H200 heads-per-program results",
        "",
        (
            f"Status: {'complete' if complete else 'PARTIAL'} "
            f"({len(records)}/{expected} workloads)."
        ),
        "",
        "Positive reductions mean lower geometric-mean latency.",
        "",
        "| Set | Workloads | Reduction vs upstream | Improved >5% | Regressed >5% |",
        "|---|---:|---:|---:|---:|",
    ]
    groups = {
        label: [r for r in records if r["set"] == label]
        for label in sorted({r["set"] for r in records})
    }
    groups["BF16 GQA-7 subset"] = [
        r for r in records if r["G"] == 7 and r["dtype"] == "bf16"
    ]
    for label, rows in groups.items():
        if not rows:
            continue
        reduction = (
            1 - statistics.geometric_mean(r["tuned_vs_main"] for r in rows)
        ) * 100
        improved = sum(r["tuned_vs_main"] < 0.95 for r in rows)
        regressed = sum(r["tuned_vs_main"] > 1.05 for r in rows)
        summary["groups"][label] = dict(
            workloads=len(rows),
            reduction_pct=reduction,
            improved_gt5=improved,
            regressed_gt5=regressed,
        )
        lines.append(
            f"| {label} | {len(rows)} | {reduction:.1f}% | {improved} | {regressed} |"
        )
    if records:
        with (args.output / "raw_results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    lines += [
        "",
        "Full query-head groups used throughout."
        if args.full_group_only
        else (
            "Workloads selecting fewer heads than MAX: "
            f"{summary['smaller_head_groups']}."
        ),
        "",
        "All recorded rows passed FP32-reference checks; any failure stops the run.",
        "See comparisons/ for per-round timings, tolerances, keys and configurations.",
        "Durations: commands.jsonl; pytest results: kernel-tests.json.",
        f"Kernel test exit codes: {summary['kernel_tests'] or 'not run yet'}.",
    ]
    if args.include_full_group and records:
        ratio = statistics.geometric_mean(r["tuned_vs_full_group"] for r in records)
        lines += [
            "",
            (
                "Reduction vs independently tuned full-group control: "
                f"{(1 - ratio) * 100:.1f}%."
            ),
        ]
    write(args.output / "summary.json", summary)
    (args.output / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage",
        default="plan",
        choices=(
            "plan",
            "all",
            "smoke",
            "tune",
            "compare",
            "kernel-tests",
            "summarize",
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run GPU stages instead of printing the plan",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-full-group", action="store_true")
    parser.add_argument(
        "--full-group-only",
        action="store_true",
        help="Use the full-group implementation pinned by the H200 serving experiment",
    )
    parser.add_argument(
        "--e2e-results",
        type=Path,
        help="Check software versions and source revisions against saved E2E metadata",
    )
    parser.add_argument("--skip-kernel-tests", action="store_true")
    parser.add_argument(
        "--jobs", nargs="+", help="Restrict all stages to the listed job IDs"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tune-rounds", type=int, default=3)
    parser.add_argument("--benchmark-rounds", type=int, default=5)
    parser.add_argument("--num-segments", type=int, default=16)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.full_group_only and args.include_full_group:
        parser.error("--full-group-only cannot be combined with --include-full-group")
    if args.e2e_results:
        args.e2e_results = args.e2e_results.resolve()
        if not args.full_group_only:
            parser.error("--e2e-results requires --full-group-only")
        if not all(
            (args.e2e_results / name).is_file()
            for name in ("environment.json", "plan.json")
        ):
            parser.error("--e2e-results must contain environment.json and plan.json")
    if args.tune_rounds <= 0 or args.benchmark_rounds <= 0:
        parser.error("Round counts must be positive")
    if args.num_segments <= 0 or args.num_segments & (args.num_segments - 1):
        parser.error("--num-segments must be a positive power of two")
    if not args.device.startswith("cuda:") or not args.device[5:].isdigit():
        parser.error("--device must be cuda:N")
    selected = [j for j in jobs() if args.jobs is None or j["id"] in args.jobs]
    if not selected or (args.jobs and set(args.jobs) - {j["id"] for j in selected}):
        parser.error("Unknown job ID; use --stage plan to list jobs")
    plan = provenance(args, selected)
    print(json.dumps(plan, indent=2), flush=True)
    if args.stage == "plan" or (not args.execute and args.stage != "summarize"):
        return
    if args.stage == "summarize":
        summarize(args, selected)
        return
    initialize(args, selected)
    stages = (
        ("smoke", "tune", "compare", "kernel-tests")
        if args.stage == "all"
        else (args.stage,)
    )
    try:
        for stage in stages:
            if stage == "kernel-tests":
                if not args.skip_kernel_tests:
                    kernel_tests(args)
            elif stage == "smoke":
                if not (args.resume and (args.output / "smoke.json").exists()):
                    run_command(args, "smoke", worker_command(args, stage))
            elif stage == "tune":
                for mode in (
                    ("full-group",)
                    if args.full_group_only
                    else ("heads", "full-group")
                    if args.include_full_group
                    else ("heads",)
                ):
                    for job in selected:
                        run_command(
                            args,
                            f"tune-{mode}-{job['id']}",
                            worker_command(args, stage)
                            + ["--job", job["id"], "--mode", mode],
                        )
                    merge_profiles(args, selected, mode)
            else:
                for job in selected:
                    run_command(
                        args,
                        f"compare-{job['id']}",
                        worker_command(args, stage) + ["--job", job["id"]],
                    )
    finally:
        summarize(args, selected)


if __name__ == "__main__":
    main()
