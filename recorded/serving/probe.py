import json
from pathlib import Path
import signal
import traceback

from common import ROOT,PR1,serving

def main():
    base=serving('probe',probe=True)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,base.cleanup)
    base.make_mixed()
    server,env=base.start_server('shape_probe',PR1,ROOT/'empty-configs')
    try:
        (ROOT/'trace'/'requests-active').touch()
        base.sanity('shape_probe')
        for case in base.CASES:
            output=base.ROOT/'results'/f'shape_probe-{case["name"]}-r0.json'
            if output.exists() and json.loads(output.read_text()).get('completed')==8:continue
            base.benchmark('shape_probe',env,case,0)
    finally:
        (ROOT/'trace'/'requests-active').unlink(missing_ok=True)
        base.stop(server)
    records=[json.loads(line) for file in (ROOT/'trace').glob('lookup-*.jsonl') for line in file.read_text().splitlines()]
    assert any(r.get('query_lens') and r['max_seqlen_q']==4096 for r in records), 'Missing actual prefill query lengths'
    assert any(r['capturing'] and r['dynamic']['is_3d'] for r in records), 'Missing decode graph keys'
    (ROOT/'probe'/'capture-summary.json').write_text(json.dumps({'records':len(records),'actual_input_records':sum(bool(r.get('query_lens')) for r in records),'decode_graph_records':sum(r['capturing'] and r['dynamic']['is_3d'] for r in records),'trace_directory':str(ROOT/'trace'),'note':'Untimed instrumentation, six original workload families and basic answer checks.'},indent=2)+'\n')
    base.update(state='completed',stage='shape_probe_done')

if __name__=='__main__':main()
