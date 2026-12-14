import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from common import ROOT,PR1

current=None
def update(**fields):
    output={'pid':os.getpid(),'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**fields}
    tmp=ROOT/'pipeline-progress.tmp';tmp.write_text(json.dumps(output,indent=2)+'\n');tmp.replace(ROOT/'pipeline-progress.json')
    print(json.dumps(output),flush=True)

def stop(*args):
    global current
    if current is not None and current.poll() is None:
        os.killpg(current.pid,signal.SIGTERM)
        try:current.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(current.pid,signal.SIGKILL);current.wait(timeout=15)
    if args:raise SystemExit(143)

def step(name,script,marker):
    global current
    if marker.exists():
        update(state='running',stage=name,result='existing completed stage reused');return
    env=os.environ.copy();env['PYTHONPATH']=str(ROOT)+os.pathsep+str(PR1)
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_TRITON_USE_TD='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
    env.pop('UA_LOCAL_CAPTURE_DIR',None)
    log=ROOT/'logs'/f'{name}.log'
    with log.open('a') as stream:
        current=subprocess.Popen([sys.executable,str(ROOT/script)],cwd=PR1,env=env,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    update(state='running',stage=name,child_pid=current.pid,log=str(log))
    code=current.wait();current=None
    if code or not marker.exists():raise RuntimeError(f'{name} failed with exit {code}; see {log}')

def main():
    lock=(ROOT/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    update(state='running',stage='waiting_for_existing_serving_probe')
    marker=ROOT/'probe'/'capture-summary.json'
    while not marker.exists():
        status=json.loads((ROOT/'probe'/'progress.json').read_text())
        if status.get('state')=='failed':raise RuntimeError('Serving probe failed')
        try:os.kill(status['pid'],0)
        except ProcessLookupError:raise RuntimeError('Serving probe exited before producing capture-summary.json')
        time.sleep(5)
    step('tuning','tune_local.py',ROOT/'tuning'/'summary.json')
    step('coverage','coverage.py',ROOT/'coverage-summary.json')
    step('evaluation','evaluate.py',ROOT/'comparison.json')
    update(state='completed',stage='done',results=str(ROOT/'comparison.json'))

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        update(state='failed',error=str(exc));traceback.print_exc();raise
    finally:stop()
