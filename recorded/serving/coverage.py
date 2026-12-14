import json
from pathlib import Path
import signal

from common import ROOT,PR1,serving

def main():
    base=serving('coverage',probe=True)
    trace=ROOT/'coverage-trace';trace.mkdir(exist_ok=True)
    original_env=base.env_for
    def env_for(source,folder=None,trace_unused=None):
        env=original_env(source,folder,None);env['UA_LOCAL_CAPTURE_DIR']=str(trace);return env
    base.env_for=env_for
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,base.cleanup)
    server,env=base.start_server('profile_coverage',PR1,ROOT/'configs')
    try:
        (trace/'requests-active').touch()
        base.sanity('profile_coverage')
        base.make_mixed()
        for case in base.CASES:base.benchmark('profile_coverage',env,case,0)
    finally:
        (trace/'requests-active').unlink(missing_ok=True);base.stop(server)
    rows=[json.loads(l) for p in trace.glob('lookup-*.jsonl') for l in p.read_text().splitlines()]
    graphs=[r for r in rows if r['capturing'] and r['dynamic']['is_3d'] and r['max_seqlen_q']==1]
    assert graphs and all(r['selected'] is not None for r in graphs)
    actual=[r for r in rows if r.get('eligible') and r.get('query_lens') and r.get('kv_lens') and max(r['kv_lens'])>=128]
    selected=[r for r in actual if r['selected'] is not None]
    assert actual and len(selected)/len(actual)>=.9,(len(selected),len(actual))
    assert any(not r['dynamic']['is_3d'] for r in selected)
    output={'state':'passed','decode_graph_lookups':len(graphs),'decode_graph_selections':sum(r['selected'] is not None for r in graphs),'actual_unique_eligible_lookups':len(actual),'actual_unique_profile_selections':len(selected),'records':rows,'note':'Untimed coverage run. Instrumentation is absent from the performance servers. Lookup counts are not GPU execution counts.'}
    (ROOT/'coverage-summary.json').write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':main()
