#!/usr/bin/env python3
"""Local B580 experiment. Run detached; all output stays beside this file."""
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parent
PR1=Path('/home/sthomson/triton/Xe-Forge/worktrees/vllm-ua-offline-upstream-20261208')
BASE=ROOT/'baseline-src'
MODEL=Path('/tmp/ua-e2e-huggingface/Qwen3-4B')
PORT=18080
URL=f'http://127.0.0.1:{PORT}'
CLI=[sys.executable,'-m','vllm.entrypoints.cli.main']
VARIANTS=[('upstream',BASE,None),('port_heuristic',PR1,ROOT/'empty-configs'),('port_tuned',PR1,ROOT/'configs')]
CASES=[
 {'name':'decode_c1','input':128,'output':256,'concurrency':1},
 {'name':'decode_c4','input':128,'output':256,'concurrency':4},
 {'name':'prefill_c1','input':4096,'output':64,'concurrency':1},
 {'name':'prefill_c2','input':4096,'output':64,'concurrency':2},
 {'name':'long_context_decode','input':4096,'output':256,'concurrency':1},
 {'name':'mixed_c4','input':None,'output':None,'concurrency':4},
]
REPEATS=3
PROMPTS=8
SERVER_ARGS=['serve',str(MODEL),'--served-model-name','qwen3-4b',
 '--host','127.0.0.1','--port',str(PORT),'--dtype','bfloat16','--tensor-parallel-size','1',
 '--attention-config',json.dumps({'backend':'TRITON_ATTN'}),
 '--block-size','64','--kv-cache-dtype','auto','--kv-cache-memory-bytes','1342177280',
 '--max-model-len','6144','--max-num-seqs','4','--max-num-batched-tokens','4096',
 '--disable-prefix-caching','--seed','1729',
 '--compilation-config',json.dumps({'cudagraph_capture_sizes':[1,2,4],'max_cudagraph_capture_size':4}),
 '--generation-config','vllm']
active=[]
status={'state':'starting','pid':os.getpid(),'started_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'completed_benchmarks':0,'total_benchmarks':len(VARIANTS)*len(CASES)*REPEATS}
def update(**kw):
 status.update(kw); status['updated_at']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
 temp=ROOT/'progress.tmp'; temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(ROOT/'progress.json')
 print(json.dumps(kw),flush=True)
def request(path,body=None,timeout=600):
 data=None if body is None else json.dumps(body).encode()
 req=urllib.request.Request(URL+path,data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as r:
  raw=r.read()
 return json.loads(raw) if raw else None
def env_for(source,folder=None,trace=None):
 env=os.environ.copy()
 env.update({'PYTHONPATH':str(source),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
 'VLLM_TRITON_USE_TD':'1','VLLM_WORKER_MULTIPROC_METHOD':'spawn','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1'})
 env.pop('VLLM_TUNED_CONFIG_FOLDER',None);env.pop('UA_E2E_TRACE_DIR',None)
 if folder: env['VLLM_TUNED_CONFIG_FOLDER']=str(folder)
 if trace:
  trace.mkdir(exist_ok=True);env['UA_E2E_TRACE_DIR']=str(trace)
  env['PYTHONPATH']=str(ROOT/'diagnostics-hook')+os.pathsep+str(source)
 return env
def stop(p):
 if p.poll() is None:
  os.killpg(p.pid,signal.SIGTERM)
  try:p.wait(timeout=45)
  except subprocess.TimeoutExpired:
   os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=20)
 if p in active:active.remove(p)
def cleanup(*_):
 for p in list(active):
  try:stop(p)
  except Exception:pass
 if _:raise SystemExit(143)
def start_server(name,source,folder,trace=None):
 with socket.socket() as sock:
  sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
  sock.bind(('127.0.0.1',PORT))
 env=env_for(source,folder,trace)
 probe=subprocess.check_output([sys.executable,'-c','import vllm; print(vllm.__file__)'],cwd=source,env=env,text=True)
 assert str(source/'vllm'/'__init__.py') in probe,probe
 log=ROOT/f'{name}-server.log'
 with log.open('w') as out:
  p=subprocess.Popen(CLI+SERVER_ARGS,cwd=source,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
 active.append(p);update(state='server_starting',stage=name,server_pid=p.pid,server_log=str(log))
 with (ROOT/f'{name}-command.json').open('w') as f:
  json.dump({'argv':CLI+SERVER_ARGS,'source':str(source),'env':{k:env[k] for k in ('PYTHONPATH','VLLM_TRITON_USE_TD','VLLM_WORKER_MULTIPROC_METHOD','VLLM_TUNED_CONFIG_FOLDER','UA_E2E_TRACE_DIR') if k in env}},f,indent=2)
 deadline=time.monotonic()+1800
 while time.monotonic()<deadline:
  if p.poll() is not None:raise RuntimeError(f'{name} server exited {p.returncode}; see {log}')
  try:
   request('/health',timeout=3)
   update(state='server_ready',stage=name);return p,env
  except (urllib.error.URLError,TimeoutError,ConnectionError):time.sleep(3)
 raise TimeoutError(f'{name} did not become ready in 30 minutes')
def sanity(name):
 checks=[('What is 2 + 2? Reply with only the number.','4'),('What is the capital of France? Reply with only its name.','paris'),('How many sides does a hexagon have? Reply with only the number.','6')]
 records=[]
 for prompt,expected in checks:
  response=request('/v1/chat/completions',{'model':'qwen3-4b','messages':[{'role':'user','content':prompt}],'temperature':0,'max_tokens':32,'chat_template_kwargs':{'enable_thinking':False}})
  answer=response['choices'][0]['message'].get('content') or ''
  ok=re.search(r'\b'+re.escape(expected)+r'\b',answer.lower()) is not None
  records.append({'prompt':prompt,'expected':expected,'answer':answer,'passed':ok,'response':response})
 (ROOT/f'{name}-sanity.json').write_text(json.dumps(records,indent=2)+'\n')
 assert all(x['passed'] for x in records),f'{name}: basic answer sanity failed'
def diagnostic():
 trace=ROOT/'profile-trace';p,_=start_server('profile_diagnostic',PR1,ROOT/'configs',trace)
 try:
  sanity('profile_diagnostic')
  update(state='diagnostic_requests',stage='profile_diagnostic')
  body={'model':'qwen3-4b','prompt':[1000+(i*13)%40000 for i in range(4096)],'max_tokens':16,'temperature':0,'ignore_eos':True}
  response=request('/v1/completions',body)
  assert response['usage']['completion_tokens']==16,response
  (ROOT/'diagnostic-response.json').write_text(json.dumps(response,indent=2)+'\n')
 finally:stop(p)
 records=[json.loads(l) for f in trace.glob('lookup-*.jsonl') for l in f.read_text().splitlines()]
 hits=[r for r in records if r['selected'] is not None]
 assert any(not r['dynamic']['is_3d'] for r in hits),'No actual prefill profile selected'
 assert any(r['dynamic']['is_3d'] and r['dynamic']['q_len_bucket']==0 for r in hits),'No actual decode profile selected'
 coverage={'unique_lookups':len(records),'unique_selections':len(hits),'selections':hits,'note':'Untimed diagnostic. Performance servers run without the diagnostic hook; graph replays do not perform Python lookups.'}
 (ROOT/'profile-coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
 update(state='diagnostic_passed',profile_hits=len(hits))
def make_mixed():
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
 rows=[]
 for i,n in enumerate([128,4096,256,2048,4096,128,1024,3072]):
  prompt=(' Example'+str(i))*n
  ids=tok.encode(prompt,add_special_tokens=False)[:n]
  text=tok.decode(ids)
  rows.append({'prompt':text,'output_tokens':256 if n<=256 else 64,'input_tokens':len(tok.encode(text,add_special_tokens=False))})
 (ROOT/'mixed.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
def benchmark(name,env,case,rep):
 stem=f'{name}-{case["name"]}-r{rep}'
 args=['bench','serve','--backend','vllm','--base-url',URL,'--endpoint','/v1/completions',
 '--model','qwen3-4b','--tokenizer',str(MODEL),'--num-prompts',str(PROMPTS),'--max-concurrency',str(case['concurrency']),
 '--request-rate','inf','--num-warmups','2','--ignore-eos','--save-result','--save-detailed',
 '--result-dir',str(ROOT/'results'),'--result-filename',stem+'.json','--seed',str(1729+rep),
 '--percentile-metrics','ttft,tpot,itl,e2el','--metric-percentiles','50,90,99',
 '--extra-body',json.dumps({'temperature':0})]
 if case['input'] is None:
  args+=['--dataset-name','custom','--dataset-path',str(ROOT/'mixed.jsonl'),'--custom-output-len','-1','--skip-chat-template','--disable-shuffle']
 else:
  args+=['--dataset-name','random','--random-input-len',str(case['input']),'--random-output-len',str(case['output']),'--random-range-ratio','0']
 update(state='benchmarking',stage=name,workload=case['name'],repeat=rep)
 (ROOT/'commands.jsonl').open('a').write(json.dumps({'stem':stem,'argv':CLI+args})+'\n')
 with (ROOT/'logs'/f'{stem}.log').open('w') as out:
  p=subprocess.Popen(CLI+args,cwd=PR1,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
 active.append(p)
 try:rc=p.wait(timeout=1800)
 finally:
  if p.poll() is None:stop(p)
  elif p in active:active.remove(p)
 assert rc==0,f'benchmark failed: {stem} (exit {rc})'
 result=json.loads((ROOT/'results'/f'{stem}.json').read_text())
 assert result.get('completed')==PROMPTS,(stem,result.get('completed'),result.get('failed'))
 assert not result.get('failed',0),(stem,'failed requests')
 update(completed_benchmarks=status['completed_benchmarks']+1)
def summarize():
 import statistics
 records=[]
 for case in CASES:
  row={'workload':case['name']}
  for name,_,_ in VARIANTS:
   data=[json.loads((ROOT/'results'/f'{name}-{case["name"]}-r{i}.json').read_text()) for i in range(1,REPEATS+1)]
   row[name]={k:statistics.median(d[k] for d in data) for k in ('request_throughput','output_throughput','mean_ttft_ms','mean_tpot_ms','mean_itl_ms') if all(k in d for d in data)}
  records.append(row)
 (ROOT/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
def main():
 lock=(ROOT/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for folder in ('logs','results','empty-configs'):(ROOT/folder).mkdir(exist_ok=True)
 (ROOT/'pid').write_text(str(os.getpid())+'\n')
 plan={'model':'Qwen/Qwen3-4B','model_revision':'1cfa9a7208912126459214e8b04321603b3df60c','base_sha':'9b2d6eb3461a28fe0309df343b612149db523a05','port_sha':'5c5e0045e3dd353d1585e7d9d8dbadf1b8ce4d07','ci_run':48161115787,'full_head_groups':True,'server_args':SERVER_ARGS,'cases':CASES,'repeats':REPEATS,'prompts_per_case':PROMPTS,'variant_order':[v[0] for v in VARIANTS],'diagnostic_hook_during_performance':False,'python':sys.version,'packages':{n:importlib.metadata.version(n) for n in ('torch','triton','triton-xpu','transformers','vllm','vllm-xpu-kernels')}}
 (ROOT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=PR1,text=True).strip()==plan['port_sha']
 assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=PR1,text=True).strip()
 make_mixed()
 if not (ROOT/'profile-coverage.json').exists():diagnostic()
 else:update(state='diagnostic_reused',profile_hits=json.loads((ROOT/'profile-coverage.json').read_text())['unique_selections'])
 for name,source,folder in VARIANTS:
  p,env=start_server(name,source,folder)
  try:
   sanity(name)
   for rep in range(1,REPEATS+1):
    # Rotate workload order between repeats; use the same rotation per variant.
    cases=CASES[rep-1:]+CASES[:rep-1]
    for case in cases:benchmark(name,env,case,rep)
  finally:stop(p)
 summarize();update(state='completed',stage='done',finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
if __name__=='__main__':
 signal.signal(signal.SIGTERM,cleanup);signal.signal(signal.SIGINT,cleanup)
 try:main()
 except BaseException as exc:
  update(state='failed',error=str(exc));traceback.print_exc();raise
 finally:cleanup()
