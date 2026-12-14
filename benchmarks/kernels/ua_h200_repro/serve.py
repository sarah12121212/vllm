# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune full-group Qwen3-8B attention, then compare H200 serving performance."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parent
CHECKOUT = ROOT.parents[2]
SOURCE = "f363c5dec3ee3d18f10adcff376dd1be4648a25d"
BASELINE = "9b2d6eb3461a28fe0309df343b612149db523a05"
MODEL = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
WORKLOADS = [
    {"name": "prefill", "input": 4096, "output": 64, "concurrency": 1},
    {"name": "decode", "input": 128, "output": 256, "concurrency": 4},
    {"name": "mixed", "input": None, "output": None, "concurrency": 4},
]
ENGINE = {
    "dtype": "bfloat16",
    "tensor_parallel_size": 1,
    "attention_config": {"backend": "TRITON_ATTN"},
    "block_size": 16,
    "kv_cache_dtype": "auto",
    "kv_cache_memory_bytes": 8 * 1024**3,
    "max_model_len": 6144,
    "max_num_seqs": 4,
    "max_num_batched_tokens": 4096,
    "enable_prefix_caching": False,
    "enable_chunked_prefill": True,
    "compilation_config": {
        "cudagraph_capture_sizes": [1, 2, 4],
        "max_cudagraph_capture_size": 4,
    },
    "generation_config": "vllm",
}
METRICS = ("request_throughput", "output_throughput", "mean_ttft_ms", "mean_tpot_ms")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def profile_hashes(folder):
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.glob("*.json"))
    }


def git(*args):
    return subprocess.check_output(["git", "-C", str(CHECKOUT), *args], text=True)


def environment(plan, source, profiles, trace=None):
    env = os.environ.copy()
    index = int(plan["device"].split(":")[1])
    visible = env.get("CUDA_VISIBLE_DEVICES")
    gpu = visible.split(",")[index] if visible else str(index)
    env.update(
        CUDA_VISIBLE_DEVICES=gpu,
        PYTHONPATH=os.pathsep.join([str(ROOT), str(source)]),
        VLLM_TRITON_USE_TD="0",
        VLLM_TUNED_CONFIG_FOLDER=str(profiles),
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    for name in ("UA_H200_TRACE", "UA_LOCAL_CAPTURE_DIR", "UA_E2E_TRACE_DIR"):
        env.pop(name, None)
    if trace:
        env["UA_H200_TRACE"] = str(trace)
        env["PYTHONPATH"] = str(ROOT / "serving_hook") + os.pathsep + env["PYTHONPATH"]
    return env


def record(output, label, command, source, env):
    entry = {
        "label": label,
        "argv": list(map(str, command)),
        "cwd": str(source),
        "started_utc": datetime.now(UTC).isoformat(),
        "env": {
            key: env[key]
            for key in (
                "PYTHONPATH",
                "CUDA_VISIBLE_DEVICES",
                "VLLM_TRITON_USE_TD",
                "VLLM_TUNED_CONFIG_FOLDER",
                "UA_H200_TRACE",
                "UA_H200_OUTPUT",
                "UA_H200_SOURCE",
            )
            if key in env
        },
    }
    with (output / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(entry) + "\n")


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=20)


def command(output, label, argv, source, env):
    record(output, label, argv, source, env)
    print(f"{label}: {output / 'logs' / (label + '.log')}", flush=True)
    with (output / "logs" / f"{label}.log").open("w") as log:
        process = subprocess.Popen(
            argv,
            cwd=source,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait()
            if code:
                raise RuntimeError(f"{label} failed ({code}); see {log.name}")
        finally:
            stop(process)


def request(plan, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{plan['port']}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600 if body else 3) as response:
        content = response.read()
    return json.loads(content) if content else None


@contextmanager
def server(plan, output, label, source, profiles, trace=None):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", plan["port"]))
    env = environment(plan, source, profiles, trace)
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        plan["model_path"],
        "--served-model-name",
        "qwen3-8b",
        "--host",
        "127.0.0.1",
        "--port",
        str(plan["port"]),
        "--seed",
        str(plan["seed"]),
    ]
    for key, value in ENGINE.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            argv.append(flag if value else "--disable-prefix-caching")
        else:
            argv.extend(
                [flag, json.dumps(value) if isinstance(value, dict) else str(value)]
            )
    record(output, label, argv, source, env)
    log_path = output / "logs" / f"{label}-server.log"
    print(f"Starting {label}: {log_path}", flush=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            argv,
            cwd=source,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 900
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{label} server exited; see {log_path}")
                try:
                    request(plan, "/health")
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"{label} server startup exceeded 900s"
                        ) from None
                    time.sleep(2)
            yield env
        finally:
            stop(process)


def sanity(plan, output, label):
    rows = []
    for prompt, answer in (
        ("What is 2 + 2?", "4"),
        ("What is the capital of France?", "paris"),
    ):
        response = request(
            plan,
            "/v1/chat/completions",
            {
                "model": "qwen3-8b",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        text = response["choices"][0]["message"].get("content") or ""
        rows.append(
            {
                "prompt": prompt,
                "response": response,
                "passed": re.search(r"\b" + re.escape(answer) + r"\b", text.lower())
                is not None,
            }
        )
    write(output / "sanity" / f"{label}.json", rows)
    if not all(row["passed"] for row in rows):
        raise RuntimeError(f"Basic answer check failed: {label}")


def benchmark(plan, output, label, case, repeat, count, env, source):
    name = f"{label}-{case['name']}-r{repeat}.json"
    destination = output / "results" / name
    if destination.exists():
        row = read(destination)
        if row.get("completed") == count and not row.get("failed", 0):
            return
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--base-url",
        f"http://127.0.0.1:{plan['port']}",
        "--endpoint",
        "/v1/completions",
        "--model",
        "qwen3-8b",
        "--tokenizer",
        plan["model_path"],
        "--num-prompts",
        str(count),
        "--max-concurrency",
        str(case["concurrency"]),
        "--request-rate",
        "inf",
        "--num-warmups",
        "2",
        "--ignore-eos",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(output / "results"),
        "--result-filename",
        name,
        "--seed",
        str(plan["seed"] + repeat),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,90,99",
        "--extra-body",
        '{"temperature":0}',
    ]
    if case["input"] is None:
        argv.extend(
            [
                "--dataset-name",
                "custom",
                "--dataset-path",
                str(output / "mixed.jsonl"),
                "--custom-output-len",
                "-1",
                "--skip-chat-template",
                "--disable-shuffle",
            ]
        )
    else:
        argv.extend(
            [
                "--dataset-name",
                "random",
                "--random-input-len",
                str(case["input"]),
                "--random-output-len",
                str(case["output"]),
                "--random-range-ratio",
                "0",
            ]
        )
    command(output, f"{label}-{case['name']}-r{repeat}", argv, source, env)
    row = read(destination)
    if row.get("completed") != count or row.get("failed", 0):
        raise RuntimeError(f"Incomplete requests: {destination}")


def trace_rows(folder):
    return [
        json.loads(line)
        for path in sorted(folder.glob("lookup-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def tuning_cases(rows):
    cases = {}
    for row in rows:
        if not row["eligible"]:
            continue
        lengths = []
        if row["capturing"] and row["max_seqlen_q"] == 1:
            n = row["dynamic"]["num_seqs"]
            if row["tensors"]["q"]["shape"][0] == n:
                lengths = [([1] * n, [context] * n) for context in (128, 1024, 4352)]
        elif row["active"] and row.get("query_lens") and max(row["query_lens"]) > 1:
            lengths = [(row["query_lens"], row["kv_lens"])]
        for qlens, kvlens in lengths:
            if (
                len(qlens) != len(kvlens)
                or sum(qlens) != row["tensors"]["q"]["shape"][0]
                or not all(
                    0 < q <= kv <= row["max_seqlen_k"] for q, kv in zip(qlens, kvlens)
                )
            ):
                continue
            case = dict(row, query_lens=qlens, kv_lens=kvlens)
            key = json.dumps(
                [row["static"], row["dynamic"], qlens, kvlens], sort_keys=True
            )
            cases.setdefault(key, case)
    groups = {}
    for row in cases.values():
        key = json.dumps([row["static"], row["dynamic"]], sort_keys=True)
        groups.setdefault(key, []).append(row)
    selected = []
    for rows_for_key in groups.values():
        ordered = sorted(rows_for_key, key=lambda row: sum(row["kv_lens"]))
        selected.extend(
            ordered[index] for index in sorted({0, len(ordered) // 2, len(ordered) - 1})
        )
    result = [
        dict(row, id=f"serving-{index:03d}") for index, row in enumerate(selected)
    ]
    if not any(row["dynamic"]["is_3d"] for row in result) or not any(
        not row["dynamic"]["is_3d"] for row in result
    ):
        raise ValueError(
            "Probe did not capture eligible prefill and decode-graph inputs"
        )
    return result


def probe(plan, output, coverage=False):
    name = "coverage" if coverage else "probe"
    trace = output / f"{name}-trace"
    if trace.exists():
        previous = output / "attempts" / f"{name}-{time.time_ns()}"
        previous.mkdir(parents=True)
        trace.rename(previous / "trace")
        for path in (output / "results").glob(f"{name}-*-r0.json"):
            path.rename(previous / path.name)
    trace.mkdir()
    profiles = output / ("profiles" if coverage else "empty-profiles")
    with server(plan, output, name, output / "source", profiles, trace) as env:
        (trace / "requests-active").touch()
        try:
            for case in WORKLOADS:
                benchmark(
                    plan,
                    output,
                    name,
                    case,
                    0,
                    plan["num_prompts"],
                    env,
                    output / "source",
                )
        finally:
            (trace / "requests-active").unlink(missing_ok=True)
    rows = trace_rows(trace)
    actual = [row for row in rows if row["active"] or row["capturing"]]
    if not actual or any(not row["eligible"] for row in actual):
        raise RuntimeError(f"{name}: unsupported serving inputs; see {trace}")
    if coverage:
        if any(row["selected"] is None for row in actual):
            raise RuntimeError(
                "Serving fell back without a profile; see coverage trace"
            )
        write(
            output / "coverage.json",
            {
                "records": len(actual),
                "all_profile_hits": True,
                "instrumentation_absent_from_timing": True,
                "profile_sha256": profile_hashes(profiles),
            },
        )
    else:
        write(output / "workloads.json", tuning_cases(rows))


def summarize(plan, output):
    coverage = read(output / "coverage.json")
    if coverage["profile_sha256"] != profile_hashes(output / "profiles"):
        raise ValueError("Profiles changed after coverage validation")
    rows = []
    for case in WORKLOADS:
        variants = {}
        for variant in ("upstream", "heuristic", "tuned"):
            samples = [
                read(output / "results" / f"{variant}-{case['name']}-r{r}.json")
                for r in range(1, plan["rounds"] + 1)
            ]
            if any(
                s.get("completed") != plan["num_prompts"] or s.get("failed", 0)
                for s in samples
            ):
                raise ValueError(f"Incomplete results: {variant}/{case['name']}")
            variants[variant] = {
                metric: {
                    "median": statistics.median(s[metric] for s in samples),
                    "samples": [s[metric] for s in samples],
                    "min": min(s[metric] for s in samples),
                    "max": max(s[metric] for s in samples),
                }
                for metric in METRICS
            }
        changes = {}
        for metric in METRICS:
            ratio = (
                variants["tuned"][metric]["median"]
                / variants["upstream"][metric]["median"]
            )
            changes[metric] = 100 * (ratio - 1 if "throughput" in metric else 1 - ratio)
        rows.append(
            {"workload": case, "variants": variants, "improvement_pct": changes}
        )
    write(
        output / "summary.json",
        {
            "complete": True,
            "results": rows,
            "coverage": coverage,
            "numerical_checks": read(output / "tuning/complete.json"),
        },
    )
    lines = [
        "# H200 Qwen3-8B BF16 serving",
        "",
        "Cells show upstream → tuned (percentage improvement).",
        (
            f"Medians across {plan['rounds']} runs, "
            f"{plan['num_prompts']} requests per run; latencies use per-run means."
        ),
        "",
        (
            "| Workload | Request throughput (req/s) | Output throughput (tok/s) "
            "| Mean TTFT (ms) | Mean TPOT (ms) |"
        ),
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [
            f"{row['variants']['upstream'][metric]['median']:.3f} → "
            f"{row['variants']['tuned'][metric]['median']:.3f} "
            f"({row['improvement_pct'][metric]:+.2f}%)"
            for metric in METRICS
        ]
        lines.append("| " + " | ".join([row["workload"]["name"], *values]) + " |")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def execute(plan, output, stage, resume):
    if stage == "summarize":
        summarize(read(output / "plan.json"), output)
        return
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Use --resume or a new --output directory")
    output.mkdir(parents=True, exist_ok=True)
    environment_record = {
        "python": sys.version,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "triton", "vllm", "transformers", "huggingface_hub")
        },
    }
    environment_path = output / "environment.json"
    if environment_path.exists() and read(environment_path) != environment_record:
        raise ValueError("Software versions changed; use a new output directory")
    write(environment_path, environment_record)
    plan["package_revision"] = git("rev-parse", "HEAD").strip()
    plan["runner_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            ROOT / "serve.py",
            ROOT / "serving_tune.py",
            ROOT / "serving_hook/sitecustomize.py",
        )
    }
    path = output / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Revisions or settings changed; use a new output directory")
    write(path, plan)
    for folder in ("logs", "results", "sanity", "empty-profiles", "profiles", "tuning"):
        (output / folder).mkdir(exist_ok=True)
    completed_tuning = output / "tuning/complete.json"
    if completed_tuning.exists() and read(completed_tuning)[
        "profile_sha256"
    ] != profile_hashes(output / "profiles"):
        raise ValueError(
            "Completed tuning profiles changed; use a new output directory"
        )
    for folder, revision in (("source", SOURCE), ("upstream", BASELINE)):
        checkout = output / folder
        if not checkout.exists():
            git("worktree", "add", "--detach", str(checkout), revision)
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "diff", "HEAD"], cwd=checkout, text=True
        )
        if actual != revision or dirty:
            raise ValueError(f"Unexpected source changes: {checkout}")
    from transformers import AutoTokenizer

    from vllm.transformers_utils.repo_utils import hf_api

    model_path = hf_api().snapshot_download(
        repo_id=MODEL,
        revision=MODEL_REVISION,
        cache_dir=plan["model_cache"],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
    )
    plan["model_path"] = model_path
    write(output / "execution.json", plan)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    mixed = []
    for index in range(max(8, plan["num_prompts"])):
        n = (128, 4096, 256, 2048, 4096, 128, 1024, 3072)[index % 8]
        ids = tokenizer.encode(f" Example{index}" * n, add_special_tokens=False)[:n]
        mixed.append(
            json.dumps(
                {
                    "prompt": tokenizer.decode(ids),
                    "output_tokens": 256 if n <= 256 else 64,
                }
            )
        )
    (output / "mixed.jsonl").write_text("\n".join(mixed) + "\n")
    env = environment(plan, output / "source", output / "empty-profiles")
    command(
        output,
        "cuda-environment",
        [
            sys.executable,
            "-c",
            (
                "import json,torch,vllm; assert torch.cuda.is_available(); "
                "print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,"
                "gpu=torch.cuda.get_device_name(0),vllm=vllm.__file__)))"
            ),
        ],
        output / "source",
        env,
    )
    command(output, "nvidia-smi", ["nvidia-smi"], output / "source", env)
    stages = (
        ("probe", "tune", "coverage", "benchmark", "summarize")
        if stage == "all"
        else (stage,)
    )
    for name in stages:
        marker = output / f"{name}-complete.json"
        if marker.exists():
            continue
        write(output / "progress.json", {"stage": name, "state": "running"})
        if name in ("probe", "coverage"):
            probe(plan, output, coverage=name == "coverage")
        elif name == "tune":
            env["UA_H200_OUTPUT"] = str(output)
            env["UA_H200_SOURCE"] = str(output / "source")
            command(
                output,
                "tuning",
                [sys.executable, str(ROOT / "serving_tune.py")],
                output / "source",
                env,
            )
        elif name == "benchmark":
            coverage = read(output / "coverage.json")
            if not coverage["all_profile_hits"] or coverage[
                "profile_sha256"
            ] != profile_hashes(output / "profiles"):
                raise ValueError("Successful untimed profile coverage is required")
            variants = [
                ("upstream", output / "upstream", output / "empty-profiles"),
                ("heuristic", output / "source", output / "empty-profiles"),
                ("tuned", output / "source", output / "profiles"),
            ]
            for repeat in range(1, plan["rounds"] + 1):
                offset = (repeat - 1) % len(variants)
                for label, source, profiles in variants[offset:] + variants[:offset]:
                    paths = [
                        output / "results" / f"{label}-{case['name']}-r{repeat}.json"
                        for case in WORKLOADS
                    ]
                    if all(
                        path.exists()
                        and read(path).get("completed") == plan["num_prompts"]
                        and not read(path).get("failed", 0)
                        for path in paths
                    ):
                        continue
                    with server(
                        plan, output, f"{label}-r{repeat}", source, profiles
                    ) as client_env:
                        sanity(plan, output, f"{label}-r{repeat}")
                        for case in WORKLOADS:
                            benchmark(
                                plan,
                                output,
                                label,
                                case,
                                repeat,
                                plan["num_prompts"],
                                client_env,
                                source,
                            )
        else:
            summarize(plan, output)
        write(marker, {"complete": True, "finished_utc": datetime.now(UTC).isoformat()})
    write(output / "progress.json", {"stage": stage, "state": "completed"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tune-rounds", type=int, default=3)
    parser.add_argument("--warmup-ms", type=float, default=10)
    parser.add_argument("--rep-ms", type=float, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stage",
        choices=("all", "probe", "tune", "coverage", "benchmark", "summarize"),
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.device.startswith("cuda:") or not args.device[5:].isdigit():
        parser.error("--device must be cuda:N")
    if (
        min(args.num_prompts, args.rounds, args.tune_rounds, args.rep_ms) <= 0
        or args.warmup_ms < 0
        or not math.isfinite(args.rep_ms)
        or not math.isfinite(args.warmup_ms)
    ):
        parser.error(
            "Counts and measurement duration must be positive; "
            "warmup must be nonnegative; durations must be finite"
        )
    if not 0 < args.port < 65536:
        parser.error("--port must be between 1 and 65535")
    output = args.output.resolve()
    plan = {
        name: value
        for name, value in vars(args).items()
        if name not in ("output", "model_cache", "resume", "execute", "stage")
    }
    plan.update(
        source_revision=SOURCE,
        baseline_revision=BASELINE,
        model=MODEL,
        model_revision=MODEL_REVISION,
        engine=ENGINE,
        workloads=WORKLOADS,
        model_cache=str((args.model_cache or output / "model-cache").resolve()),
        full_head_groups=True,
        stages=["probe", "tune", "coverage", "benchmark", "summarize"],
    )
    if not args.execute and args.stage != "summarize":
        print(json.dumps(plan, indent=2))
        return
    if not (
        sys.version_info >= (3, 14, 4) or (3, 13, 13) <= sys.version_info < (3, 14)
    ):
        parser.error("Performance runs require Python 3.14.4+ or 3.13.13+")

    def interrupt(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        execute(plan, output, args.stage, args.resume)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as error:
        if output.exists():
            write(output / "progress.json", {"state": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
