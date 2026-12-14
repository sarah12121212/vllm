# Local diagnostics only. This directory is absent from performance PYTHONPATH.
import os
if os.environ.get('UA_LOCAL_CAPTURE_DIR'):
    import dataclasses
    import json
    from pathlib import Path
    import torch
    from vllm.v1.attention.ops import triton_unified_attention_config as runtime
    directory=Path(os.environ['UA_LOCAL_CAPTURE_DIR'])
    original_key=runtime.make_attention_key
    original_resolve=runtime.resolve_config
    seen=set()
    last={}
    def key_fn(**kw):
        key=original_key(**kw)
        capturing=torch.xpu.is_current_stream_capturing()
        row={'pid':os.getpid(),'static':dataclasses.asdict(key[0]),'dynamic':dataclasses.asdict(key[1]),'max_seqlen_q':kw['max_seqlen_q'],'max_seqlen_k':kw['max_seqlen_k'],'q_shape':list(kw['q'].shape),'q_stride':list(kw['q'].stride()),'k_shape':list(kw['k'].shape),'k_stride':list(kw['k'].stride()),'capturing':capturing}
        if not capturing and (directory/'requests-active').exists():
            row['query_lens']=kw['cu_seqlens_q'].diff().cpu().tolist() if 'cu_seqlens_q' in kw else None
            row['kv_lens']=kw['seqused_k'].cpu().tolist()
        last.clear();last.update(row)
        return key
    def resolve_fn(key,device,*,eligible=True):
        config=original_resolve(key,device,eligible=eligible)
        row={**last,'eligible':eligible,'selected':dataclasses.asdict(config) if config else None}
        marker=json.dumps({k:v for k,v in row.items() if k!='pid'},sort_keys=True)
        if marker not in seen:
            seen.add(marker)
            with (directory/f'lookup-{os.getpid()}.jsonl').open('a') as file:file.write(json.dumps(row)+'\n')
        return config
    # make_attention_key does not accept cu_seqlens_q, so capture the actual
    # wrapper inputs locally as well; no repository code or signature changes.
    from vllm.v1.attention.ops import triton_unified_attention as attention
    original_wrapper=attention.unified_attention
    def wrapper(*args,**kwargs):
        if not torch.xpu.is_current_stream_capturing() and (directory/'requests-active').exists():
            starts=kwargs.get('cu_seqlens_q')
            if starts is not None:
                last['pending_query_lens']=starts.diff().cpu().tolist()
        return original_wrapper(*args,**kwargs)
    # The backend imports the wrapper by name; install this before its import.
    attention.unified_attention=wrapper
    def key_with_lengths(**kwargs):
        pending=last.get('pending_query_lens')
        key=key_fn(**kwargs)
        if pending is not None:last['query_lens']=pending
        return key
    runtime.make_attention_key=key_with_lengths
    runtime.resolve_config=resolve_fn
