import importlib.util
import os
from pathlib import Path
import threading
import time

ROOT=Path(__file__).parent
PR1=Path('/tmp/ua-cuda-tuner-xpu-runtime-20261210/pr1')
BASE=Path('/tmp/ua-e2e-b580-20261210/baseline-src')
OLD=Path('/tmp/ua-e2e-b580-20261210')

def serving(stage,probe=False):
    spec=importlib.util.spec_from_file_location('e2e_'+stage,OLD/'run_e2e.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=ROOT/stage
    module.ROOT.mkdir(exist_ok=True)
    for folder in ('logs','results','empty-configs'):(module.ROOT/folder).mkdir(exist_ok=True)
    module.PR1=PR1;module.BASE=BASE;module.PORT=18081;module.URL='http://127.0.0.1:18081'
    module.SERVER_ARGS=list(module.SERVER_ARGS)
    module.SERVER_ARGS[module.SERVER_ARGS.index('--port')+1]='18081'
    original_env=module.env_for
    def env_for(source,folder=None,trace=None):
        env=original_env(source,folder,None)
        env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1'
        if probe:
            env['UA_LOCAL_CAPTURE_DIR']=str(ROOT/'trace')
            env['PYTHONPATH']=str(ROOT/'hook')+os.pathsep+str(source)
        return env
    module.env_for=env_for
    original_start=module.start_server
    def start_server(name,source,folder,trace=None):
        for attempt in (1,2):
            log=module.ROOT/f'{name}-server.log'
            if log.exists():
                log.rename(module.ROOT/f'{name}-server-before-attempt-{attempt}-{time.time_ns()}.log')
            state={}
            def launch(state=state):
                try:state['result']=original_start(name,source,folder,trace)
                except BaseException as error:state['error']=error
            thread=threading.Thread(target=launch,daemon=True)
            started=time.monotonic();thread.start()
            while thread.is_alive() and time.monotonic()-started<180:
                thread.join(timeout=1)
            if thread.is_alive():
                module.update(state='startup_retry',stage=name,attempt=attempt,reason='Server did not become ready within 180 seconds')
                for process in list(module.active):module.stop(process)
                thread.join(timeout=10)
                state.pop('result',None)
                state['error']=TimeoutError('Server startup exceeded 180 seconds')
                if thread.is_alive():raise RuntimeError('Startup monitor did not stop after server termination')
            if 'result' in state:return state['result']
            for process in list(module.active):module.stop(process)
            if attempt==2:raise RuntimeError(f'{name}: both startup attempts failed') from state.get('error')
            module.update(state='startup_retry',stage=name,attempt=attempt,reason=str(state.get('error')))
        raise AssertionError('Unreachable startup state')
    module.start_server=start_server
    return module
