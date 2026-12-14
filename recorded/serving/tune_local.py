from collections import defaultdict
import importlib.util
import json
import os
from pathlib import Path
import signal
import time

from vllm import LLM,SamplingParams
from vllm.v1.attention.ops import triton_unified_attention_config as runtime
from common import ROOT,PR1

def make_cases():
    records=[json.loads(l) for p in (ROOT/'trace').glob('lookup-*.jsonl') for l in p.read_text().splitlines()]
    shapes={};skipped=[]
    def add(q,k,maxq,maxk,is_3d,origin):
        counts=sum((v+63)//64 for v in k)
        if not q or len(q)!=len(k) or len(q)>4 or any(a<=0 or a>b for a,b in zip(q,k)) or counts>142:return
        identity=(tuple(q),tuple(k),maxq,maxk,is_3d)
        shapes.setdefault(identity,{'batch':len(q),'query_lens':q,'kv_lens':k,'max_seqlen_q':maxq,'max_seqlen_k':maxk,'expected_is_3d':is_3d,'origin':origin})
    for r in records:
        q=r.get('query_lens');k=r.get('kv_lens')
        if not r.get('eligible') or not q or not k or max(k)<128 or max(q)==1:continue
        if sum(q)!=r['q_shape'][0]:
            skipped.append(r);continue
        add(q,k,r['max_seqlen_q'],r['max_seqlen_k'],r['dynamic']['is_3d'],'observed_serving')
    graphs=[r for r in records if r['capturing'] and r['dynamic']['is_3d'] and r['max_seqlen_q']==1]
    assert {r['dynamic']['num_seqs'] for r in graphs}=={1,2,4}
    for n in (1,2,4):
        for context in (128,384,1024,2048,4096,4352):
            add([1]*n,[context]*n,1,6144,True,'decode_graph_context_samples')
    for contexts in ([384,4352],[128,256,1024,4096],[384,512,2048,4352]):
        add([1]*len(contexts),list(contexts),1,6144,True,'decode_graph_mixed_context_samples')
    ordered=sorted(shapes.values(),key=lambda c:(c['expected_is_3d'],-sum(c['query_lens']),c['kv_lens']))
    cases=[]
    for i,c in enumerate(ordered):
        c.update(id=f'local-{i:03d}',q_heads=32,kv_heads=8,head_size=128,dtype='bfloat16',out_dtype='bfloat16',block_size=64,num_blocks=142,use_td=True,sliding_window=0,softcap=0,q_layout='contiguous',kv_layout='interleaved',seq_threshold_3d=4,num_segments=16)
        cases.append(c)
    assert any(c['query_lens']==[4096] for c in cases)
    (ROOT/'workloads.json').write_text(json.dumps({'cases':cases,'skipped_padding_records':skipped,'note':'Prefill/mixed inputs observed in the untimed serving probe; decode contexts share the actual graph-capture keys. KV pool, strides, scales and dispatch settings match serving.'},indent=2)+'\n')
    return cases

def main():
    (ROOT/'tuning').mkdir(exist_ok=True)
    cases=make_cases()
    spec=importlib.util.spec_from_file_location('local_native_export',PR1/'benchmarks/kernels/tune_unified_attention.py')
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    os.environ['VLLM_TUNED_CONFIG_FOLDER']=str(ROOT/'empty-configs')
    model=LLM(worker_extension_cls='local_worker.LocalTuningWorker',model='/tmp/ua-e2e-huggingface/Qwen3-4B',dtype='bfloat16',tensor_parallel_size=1,attention_config={'backend':'TRITON_ATTN'},block_size=64,kv_cache_dtype='auto',kv_cache_memory_bytes=1342177280,max_model_len=6144,max_num_seqs=4,max_num_batched_tokens=4096,enable_prefix_caching=False,seed=1729,compilation_config={'cudagraph_capture_sizes':[1,2,4],'max_cudagraph_capture_size':4},generation_config='vllm')
    try:
        for qlen in (4096,128):
            model.generate([{'prompt_token_ids':[1000+(i*13)%40000 for i in range(qlen)]}],SamplingParams(max_tokens=16,temperature=0,ignore_eos=True),use_tqdm=False)
        for i,case in enumerate(cases):
            print('CASE',i+1,'/',len(cases),case,flush=True)
            model.collective_rpc('ua_local_tune_case',timeout=7200,kwargs={'case':case,'index':i,'total':len(cases)})
        grouped=defaultdict(list);case_keys={}
        for c in cases:
            row=json.loads((ROOT/'tuning'/f'{c["id"]}.json').read_text())
            key=(runtime.AttentionStaticKey(**row['static']),runtime.AttentionDynamicKey(**row['dynamic']))
            grouped[key].append(row);case_keys[c['id']]=key
        winners={key:native.choose_key(rows)['config'] for key,rows in grouped.items()}
        checks=[]
        for c in cases:
            checks.extend(model.collective_rpc('ua_local_validate',timeout=300,kwargs={'case':c,'config':winners[case_keys[c['id']]]}))
        identity=native.get_profile_identity('xpu:0')
        exported=native.save_configs(winners,identity,ROOT/'configs')
        output={'state':'completed','cases':len(cases),'keys':len(winners),'profiles':exported,'validation':checks,'full_head_groups':True,'model_resident_during_tuning':True,'native_tuner':str(PR1/'benchmarks/kernels/tune_unified_attention.py'),'finished_at':time.time()}
        (ROOT/'tuning'/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
        (ROOT/'tuning'/'progress.json').write_text(json.dumps({'state':'completed','cases':len(cases),'keys':len(winners),'finished_at':output['finished_at']},indent=2)+'\n')
        print('TUNING_COMPLETE',json.dumps(output),flush=True)
    finally:model.llm_engine.engine_core.shutdown()

if __name__=='__main__':
    def terminate(*args):raise SystemExit(143)
    signal.signal(signal.SIGTERM,terminate)
    main()
