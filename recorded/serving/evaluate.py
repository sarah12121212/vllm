import hashlib
import importlib.metadata
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

from common import ROOT,PR1,BASE,serving

def main():
    base=serving('evaluation')
    base.CASES=[{**c,'set':'tuned_workload_family'} for c in base.CASES]+[
        {'name':'heldout_prefill_1536','input':1536,'output':96,'concurrency':1,'set':'heldout_request_shape'},
        {'name':'heldout_prefill_3584','input':3584,'output':96,'concurrency':1,'set':'heldout_request_shape'},
        {'name':'heldout_decode_c3','input':192,'output':192,'concurrency':3,'set':'heldout_request_shape'},
    ]
    base.VARIANTS=[('upstream',BASE,None),('port_heuristic',PR1,ROOT/'empty-configs'),('port_tuned',PR1,ROOT/'configs')]
    base.status['total_benchmarks']=81
    base.status['completed_benchmarks']=sum(
        json.loads(file.read_text()).get('completed')==8
        for file in (base.ROOT/'results').glob('*.json')
    )
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,base.cleanup)
    base.make_mixed()
    oldplan=json.loads(Path('/tmp/ua-e2e-b580-20261210/plan.json').read_text())
    plan={**oldplan,'port_sha':'53be3212d65538cb5ce02b1792baf2d0a856a105','profiles':'locally generated with model resident and native tuner','profile_directory':str(ROOT/'configs'),'cases':base.CASES,'variant_order':'rotated between rounds; each variant restarts its server each round','server_args':base.SERVER_ARGS,'diagnostic_hook_during_performance':False,'ci_profiles_modified':False,'python':sys.version,'packages':{n:importlib.metadata.version(n) for n in ('torch','triton','triton-xpu','transformers','vllm','vllm-xpu-kernels')}}
    (base.ROOT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=PR1,text=True).strip()==plan['port_sha']
    assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=PR1,text=True).strip()
    attention_path='vllm/v1/attention/ops/triton_unified_attention.py'
    baseline=subprocess.check_output(['git','show',f'{plan["base_sha"]}:{attention_path}'],cwd=PR1)
    assert hashlib.sha256(baseline).digest()==hashlib.sha256((BASE/attention_path).read_bytes()).digest()
    try:
        for rep in range(1,4):
            variants=base.VARIANTS[rep-1:]+base.VARIANTS[:rep-1]
            for name,source,folder in variants:
                expected=[base.ROOT/'results'/f'{name}-{c["name"]}-r{rep}.json' for c in base.CASES]
                if all(p.exists() and json.loads(p.read_text()).get('completed')==8 for p in expected):continue
                server,env=base.start_server(f'{name}-r{rep}',source,folder)
                assert 'UA_LOCAL_CAPTURE_DIR' not in env
                try:
                    base.sanity(f'{name}-r{rep}')
                    cases=base.CASES[rep-1:]+base.CASES[:rep-1]
                    for case in cases:
                        output=base.ROOT/'results'/f'{name}-{case["name"]}-r{rep}.json'
                        if output.exists() and json.loads(output.read_text()).get('completed')==8:continue
                        base.benchmark(name,env,case,rep)
                finally:base.stop(server)
        base.summarize()
        comparisons=[]
        summary=json.loads((base.ROOT/'summary.json').read_text())
        for row in summary:
            result={'workload':row['workload'],'set':next(c['set'] for c in base.CASES if c['name']==row['workload'])}
            for reference in ('upstream','port_heuristic'):
                result['tuned_vs_'+reference]={metric:100*(row['port_tuned'][metric]/row[reference][metric]-1) for metric in row['port_tuned'] if row[reference].get(metric)}
            comparisons.append(result)
        (ROOT/'comparison.json').write_text(json.dumps({'note':'Median of three run means, eight requests per run, two warmups, variant order rotated across rounds. Locally tuned profiles; heldout labels apply to request shapes, which can share attention keys with tuned workloads.','results':comparisons},indent=2)+'\n')
        base.update(state='completed',stage='done',finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    finally:base.cleanup()

if __name__=='__main__':main()
