# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the native full-group tuner inside a model-resident CUDA worker."""

import importlib.util
import os
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from serve import ENGINE, profile_hashes, read, write

OUTPUT = Path(os.environ.get("UA_H200_OUTPUT", "."))
SOURCE = Path(os.environ.get("UA_H200_SOURCE", "."))


class ServingTuningWorker:
    def native(self):
        if not hasattr(self, "_ua_tuner"):
            path = SOURCE / "benchmarks/kernels/tune_unified_attention.py"
            spec = importlib.util.spec_from_file_location(
                "ua_h200_serving_native", path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            assert Path(module.runtime.__file__).is_relative_to(SOURCE)
            assert (
                "heads_per_program"
                not in module.runtime.AttentionConfig.__dataclass_fields__
            )
            self._ua_tuner = module
        return self._ua_tuner

    def inputs(self, case):
        native = self.native()
        tensors, static = case["tensors"], case["static"]
        qheads, kvheads, dim = (
            tensors["q"]["shape"][1],
            tensors["k"]["shape"][2],
            static["head_size"],
        )
        shape = {
            "batch": len(case["query_lens"]),
            "query_lens": case["query_lens"],
            "kv_lens": case["kv_lens"],
            "q_heads": qheads,
            "kv_heads": kvheads,
            "head_size": dim,
            "dtype": "bfloat16",
            "out_dtype": "bfloat16",
            "block_size": static["block_size"],
            "num_blocks": tensors["k"]["shape"][0],
            "use_td": False,
            "sliding_window": 0,
            "softcap": 0,
            "q_layout": "qkv"
            if tensors["q"]["stride"][0] != qheads * dim
            else "contiguous",
            "kv_layout": "interleaved"
            if tensors["k"]["stride"][-2] == 2 * dim
            else "contiguous",
            "seq_threshold_3d": case["seq_threshold_3d"],
            "num_segments": case["num_segments"],
            "softmax_scale": case["softmax_scale"],
        }
        inputs = native.allocate_case(
            shape, torch.device("cuda:0"), read(OUTPUT / "execution.json")["seed"]
        )
        for name in ("q", "k", "v", "out"):
            actual = {
                "shape": list(inputs[name].shape),
                "stride": list(inputs[name].stride()),
            }
            if actual != tensors[name]:
                raise ValueError(
                    f"Serving layout differs for {name}: {actual} != {tensors[name]}"
                )
        for name in ("block_table", "cu_seqlens_q", "seqused_k"):
            source = inputs[name]
            destination = torch.empty_strided(
                tensors[name]["shape"],
                tensors[name]["stride"],
                dtype=source.dtype,
                device=source.device,
            )
            destination.zero_()
            slices = tuple(slice(0, size) for size in source.shape)
            destination[slices].copy_(source)
            inputs[name] = destination
        inputs.update(
            max_seqlen_q=case["max_seqlen_q"], max_seqlen_k=case["max_seqlen_k"]
        )
        n = len(case["query_lens"])
        inputs["k_descale"] = torch.ones((), device="cuda:0").expand(n, kvheads)
        inputs["v_descale"] = torch.ones((), device="cuda:0").expand(n, kvheads)
        return inputs

    @torch.inference_mode()
    def ua_tune(self, case, index, total):
        native = self.native()
        inputs = self.inputs(case)
        key = native.attention_key(inputs)
        assert asdict(key[0]) == case["static"] and asdict(key[1]) == case["dynamic"]
        path = OUTPUT / "tuning" / f"{case['id']}.json"
        if path.exists() and read(path).get("complete"):
            if read(path)["case"] != case:
                raise ValueError(f"Workload changed: {path}")
            return
        options = [
            {
                "id": native.config_id(config),
                "config": config,
                "status": "pending",
                "samples_ms": [],
            }
            for config in native.candidate_configs(key[0], key[1].is_3d)
            if native.runtime.validate_config(
                native.runtime.AttentionConfig(**config), key[0], "cuda"
            )
        ]
        assert all("heads_per_program" not in option["config"] for option in options)
        row = {
            "case": case,
            "static": asdict(key[0]),
            "dynamic": asdict(key[1]),
            "id": case["id"],
            "options": options,
            "complete": False,
        }
        write(path, row)
        plan = read(OUTPUT / "execution.json")
        for round_index in range(plan["tune_rounds"]):
            print(
                f"Tuning {index + 1}/{total}, round {round_index + 1}, "
                f"{len(options)} candidates",
                flush=True,
            )
            native.time_options(
                options,
                inputs,
                torch.device("cuda:0"),
                plan["seed"] + index + round_index,
                num_rounds=1,
                warmup_ms=plan["warmup_ms"],
                rep_ms=plan["rep_ms"],
            )
            write(path, row)
        native.choose_key([row])
        row["complete"] = True
        write(path, row)

    @torch.inference_mode()
    def ua_validate(self, case, config):
        native, inputs = self.native(), self.inputs(case)
        qheads, kvheads, dim = (
            inputs["q"].shape[1],
            inputs["k"].shape[2],
            inputs["q"].shape[2],
        )
        reference = torch.empty_like(inputs["out"], dtype=torch.float32)
        offset = 0
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for index, (qlen, kvlen) in enumerate(
                zip(case["query_lens"], case["kv_lens"])
            ):
                count = (kvlen + case["static"]["block_size"] - 1) // case["static"][
                    "block_size"
                ]
                pages = inputs["block_table"][index, :count].long()
                key = (
                    inputs["k"]
                    .index_select(0, pages)
                    .reshape(-1, kvheads, dim)[:kvlen]
                    .float()
                )
                value = (
                    inputs["v"]
                    .index_select(0, pages)
                    .reshape(-1, kvheads, dim)[:kvlen]
                    .float()
                )
                key, value = (
                    key.permute(1, 2, 0)[:, None],
                    value.permute(1, 0, 2)[:, None],
                )
                positions = torch.arange(kvlen, device="cuda:0")
                for start in range(0, qlen, 128):
                    end = min(qlen, start + 128)
                    query = (
                        inputs["q"][offset + start : offset + end]
                        .float()
                        .reshape(end - start, kvheads, qheads // kvheads, dim)
                    )
                    scores = (
                        torch.matmul(query.permute(1, 2, 0, 3), key)
                        * case["softmax_scale"]
                    )
                    qpos = kvlen - qlen + torch.arange(start, end, device="cuda:0")
                    scores.masked_fill_(
                        ~(positions[None, :] <= qpos[:, None])[None, None],
                        float("-inf"),
                    )
                    result = torch.matmul(torch.softmax(scores, dim=-1), value)
                    reference[offset + start : offset + end] = result.permute(
                        2, 0, 1, 3
                    ).reshape(end - start, qheads, dim)
                offset += qlen
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
        checks = {}
        for label, setting in (
            ("heuristic", None),
            ("tuned", native.runtime.AttentionConfig(**config)),
        ):
            with native.runtime.override_config(setting):
                native.unified_attention(**inputs)
                torch.accelerator.synchronize()
            torch.testing.assert_close(
                inputs["out"].float(), reference, atol=0.025, rtol=0.01
            )
            checks[label] = {
                "max_abs_error": (inputs["out"].float() - reference).abs().max().item(),
                "atol": 0.025,
                "rtol": 0.01,
            }
        return {"case": case["id"], "passed": True, "checks": checks}


def main():
    from vllm import LLM, SamplingParams

    plan, cases = read(OUTPUT / "execution.json"), read(OUTPUT / "workloads.json")
    if (OUTPUT / "tuning/complete.json").exists():
        if read(OUTPUT / "tuning/complete.json")["profile_sha256"] != profile_hashes(
            OUTPUT / "profiles"
        ):
            raise ValueError("Completed tuning profiles changed")
        return
    model = LLM(
        model=plan["model_path"],
        worker_extension_cls="serving_tune.ServingTuningWorker",
        seed=plan["seed"],
        **ENGINE,
    )
    try:
        for length in (4096, 128):
            model.generate(
                [{"prompt_token_ids": [1000] * length}],
                SamplingParams(max_tokens=16, temperature=0, ignore_eos=True),
                use_tqdm=False,
            )
        for index, case in enumerate(cases):
            model.collective_rpc(
                "ua_tune",
                timeout=7200,
                kwargs={"case": case, "index": index, "total": len(cases)},
            )
        native = ServingTuningWorker().native()
        grouped = defaultdict(list)
        for case in cases:
            row = read(OUTPUT / "tuning" / f"{case['id']}.json")
            assert row["complete"]
            key = (
                native.runtime.AttentionStaticKey(**row["static"]),
                native.runtime.AttentionDynamicKey(**row["dynamic"]),
            )
            grouped[key].append(row)
        winners = {
            key: native.choose_key(rows)["config"] for key, rows in grouped.items()
        }
        checks = []
        for case in cases:
            key = (
                native.runtime.AttentionStaticKey(**case["static"]),
                native.runtime.AttentionDynamicKey(**case["dynamic"]),
            )
            checks.extend(
                model.collective_rpc(
                    "ua_validate",
                    timeout=600,
                    kwargs={"case": case, "config": winners[key]},
                )
            )
        profiles = native.save_configs(
            winners, native.get_profile_identity("cuda:0"), OUTPUT / "profiles"
        )
        write(
            OUTPUT / "tuning/complete.json",
            {
                "complete": True,
                "cases": len(cases),
                "profiles": profiles,
                "validation": checks,
                "full_head_groups": True,
                "profile_sha256": profile_hashes(OUTPUT / "profiles"),
            },
        )
    finally:
        model.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
