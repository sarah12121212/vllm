import importlib.util
import json
from pathlib import Path
import random
import statistics
import time

import torch

ROOT=Path(__file__).parent
PR1=Path('/tmp/ua-cuda-tuner-xpu-runtime-20261210/pr1')

def write(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

class LocalTuningWorker:
    def _native(self):
        if not hasattr(self,'_ua_local_native'):
            spec=importlib.util.spec_from_file_location('local_native_tuner',PR1/'benchmarks/kernels/tune_unified_attention.py')
            native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
            self._ua_local_native=native
        return self._ua_local_native

    def _inputs(self,case):
        native=self._native();device=torch.device('xpu:0')
        inputs=native.allocate_case(case,device,1729)
        n=len(case['query_lens'])
        table=torch.zeros((4,96),device=device,dtype=torch.int32)
        counts=[(v+63)//64 for v in case['kv_lens']]
        assert sum(counts)<=142
        pages=torch.randperm(142,device=device,dtype=torch.int32)
        offset=0
        for i,count in enumerate(counts):
            table[i,:count]=pages[offset:offset+count];offset+=count
        inputs['block_table']=table[:n]
        starts=torch.zeros(5,device=device,dtype=torch.int32)
        starts[:n+1]=inputs['cu_seqlens_q'];inputs['cu_seqlens_q']=starts[:n+1]
        lengths=torch.zeros(4,device=device,dtype=torch.int32)
        lengths[:n]=inputs['seqused_k'];inputs['seqused_k']=lengths[:n]
        inputs['max_seqlen_k']=case['max_seqlen_k']
        inputs['max_seqlen_q']=case['max_seqlen_q']
        inputs['k_descale']=torch.ones((),device=device).expand(n,8)
        inputs['v_descale']=torch.ones((),device=device).expand(n,8)
        return inputs

    def ua_local_tune_case(self,case,index,total):
        with torch.inference_mode():
            return self._tune_case(case,index,total)

    def _tune_case(self,case,index,total):
        native=self._native();device=torch.device('xpu:0')
        inputs=self._inputs(case);key=native.attention_key(inputs)
        path=ROOT/'tuning'/f'{case["id"]}.json'
        if path.exists():row=json.loads(path.read_text())
        else:
            options=[]
            for cfg in native.candidate_configs(key[0],key[1].is_3d):
                if native.runtime.validate_config(native.runtime.AttentionConfig(**cfg),key[0],'xpu'):
                    options.append({'id':native.config_id(cfg),'config':cfg,'status':'pending','samples_ms':[]})
            import dataclasses
            row={'id':case['id'],'case':case,'static':dataclasses.asdict(key[0]),'dynamic':dataclasses.asdict(key[1]),'options':options,'complete':False,'started_at':time.time()}
        assert row['dynamic']['is_3d']==case['expected_is_3d'],(row['dynamic'],case)
        if row['complete']:return {'path':str(path),'complete':True}
        options=row['options'];rng=random.Random(1729+index)
        for round_index in range(3):
            order=[o for o in options if o['status'] in ('pending','ok') and len(o['samples_ms'])<=round_index]
            rng.shuffle(order)
            for option_index,option in enumerate(order):
                try:
                    native.time_options([option],inputs,device,1729+index,num_rounds=1,warmup_ms=10,rep_ms=50)
                except Exception as exc:
                    # Local orchestration records unsupported candidates, while
                    # preserving the native search, timing, and scoring rules.
                    option.update(status='compile_or_runtime_error',error=f'{type(exc).__name__}: {exc}'[:4000])
                    torch.xpu.synchronize()
                    if any(s in str(exc).lower() for s in ('device lost','out of memory','illegal memory')):raise
                if option_index%5==0 or option_index==len(order)-1:
                    write(path,row)
                    write(ROOT/'tuning'/'progress.json',{'state':'running','case':case['id'],'case_index':index+1,'total_cases':total,'round':round_index+1,'candidate':option_index+1,'round_candidates':len(order),'successful_candidates':sum(o['status']=='ok' for o in options),'failed_candidates':sum(o['status'] not in ('ok','pending') for o in options),'updated_at':time.time()})
            print('TUNING',case['id'],'round',round_index+1,'of 3','candidates',len(order),flush=True)
        row['complete']=True;row['finished_at']=time.time()
        row['individual_winner']=native.choose_key([row])
        write(path,row)
        del inputs
        return {'path':str(path),'complete':True,'candidates':len(options)}

    def ua_local_validate(self,case,config):
        with torch.inference_mode():
            native=self._native();inputs=self._inputs(case)
            with native.runtime.override_config(None):
                native.unified_attention(**inputs);torch.xpu.synchronize()
            reference=inputs['out'].clone()
            with native.runtime.override_config(native.runtime.AttentionConfig(**config)):
                native.unified_attention(**inputs);torch.xpu.synchronize()
            torch.testing.assert_close(inputs['out'],reference,atol=.003,rtol=.02)
            return {'case':case['id'],'passed':True,'max_abs_error':(inputs['out'].float()-reference.float()).abs().max().item()}
