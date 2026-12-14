# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture attention metadata only in untimed serving probes."""

import os

if os.environ.get("UA_H200_TRACE"):
    import dataclasses
    import json
    from pathlib import Path

    import torch

    from vllm.v1.attention.ops import triton_unified_attention as attention
    from vllm.v1.attention.ops import triton_unified_attention_config as runtime

    directory = Path(os.environ["UA_H200_TRACE"])
    directory.mkdir(parents=True, exist_ok=True)
    original_attention = attention.unified_attention
    original_resolve = runtime.resolve_config
    current = {}
    seen = set()

    def tensor_metadata(tensor):
        return {"shape": list(tensor.shape), "stride": list(tensor.stride())}

    def capture_attention(*args, **kwargs):
        current.clear()
        capturing = torch.cuda.is_current_stream_capturing()
        current.update(
            capturing=capturing,
            active=(directory / "requests-active").exists(),
            tensors={
                name: tensor_metadata(kwargs[name])
                for name in (
                    "q",
                    "k",
                    "v",
                    "out",
                    "block_table",
                    "cu_seqlens_q",
                    "seqused_k",
                )
            },
            max_seqlen_q=kwargs["max_seqlen_q"],
            max_seqlen_k=kwargs["max_seqlen_k"],
            softmax_scale=kwargs["softmax_scale"],
            seq_threshold_3d=kwargs["seq_threshold_3D"],
            num_segments=kwargs["num_par_softmax_segments"],
        )
        if current["active"] and not capturing:
            current["query_lens"] = kwargs["cu_seqlens_q"].diff().cpu().tolist()
            current["kv_lens"] = kwargs["seqused_k"].cpu().tolist()
        return original_attention(*args, **kwargs)

    def capture_selection(key, device, *, eligible=True):
        config = original_resolve(key, device, eligible=eligible)
        row = dict(
            current,
            static=dataclasses.asdict(key[0]),
            dynamic=dataclasses.asdict(key[1]),
            eligible=eligible,
            selected=dataclasses.asdict(config) if config else None,
        )
        identity = json.dumps(row, sort_keys=True)
        if identity not in seen:
            seen.add(identity)
            with (directory / f"lookup-{os.getpid()}.jsonl").open("a") as stream:
                stream.write(identity + "\n")
        return config

    attention.unified_attention = capture_attention
    runtime.resolve_config = capture_selection
