"""Local B580 comparison of upstream, PR1 heuristics and loaded profiles."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / 'plan.json').read_text())
VARIANTS = PLAN['variants']
active = None


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def implementation():
    import torch
    import vllm.v1.attention.ops as ops
    ops.__path__.insert(0, str(ROOT / 'snapshot/ops'))
    from vllm.v1.attention.ops import triton_unified_attention as pr1
    from vllm.v1.attention.ops import triton_unified_attention_config as runtime
    assert str(ROOT / 'snapshot/ops') in pr1.__file__, pr1.__file__
    assert str(ROOT / 'snapshot/ops') in runtime.__file__, runtime.__file__
    runtime._BUNDLED_DIR = ROOT / 'empty-configs'
    upstream = load('comparison_upstream_attention', ROOT / 'snapshot/upstream_attention.py')
    torch.xpu.set_device(0)
    torch.set_float32_matmul_precision('highest')
    return torch, pr1, upstream, runtime


def reference_attention(torch, inputs, case):
    """FP32 paged causal GQA reference for the CI inputs' KVQuantMode.NONE."""
    qlens = [q for q, _ in case['seq_lens']]
    kvlens = [k for _, k in case['seq_lens']]
    heads, kvheads, dim = case['q_heads'], case['k_heads'], case['head_size']
    group = heads // kvheads
    result = torch.empty(inputs['q'].shape, dtype=torch.float32, device=inputs['q'].device)
    query_start = 0
    for sequence, (qlen, kvlen) in enumerate(zip(qlens, kvlens)):
        count = (kvlen + case['block_size'] - 1) // case['block_size']
        indices = inputs['block_table'][sequence, :count].long()

        def gather(cache):
            # Byte indexing also works on stacks lacking FP8 index_select.
            source = cache.view(torch.uint8) if cache.element_size() == 1 else cache
            selected = source.index_select(0, indices)
            if cache.element_size() == 1:
                selected = selected.view(cache.dtype)
            return selected.reshape(-1, kvheads, dim)[:kvlen].float()

        key, value = gather(inputs['k']), gather(inputs['v'])
        key = key.permute(1, 2, 0)[:, None]
        value = value.permute(1, 0, 2)[:, None]
        positions = torch.arange(kvlen, device=inputs['q'].device)
        for start in range(0, qlen, 128):
            end = min(start + 128, qlen)
            query = inputs['q'][query_start + start:query_start + end].float()
            query = query.reshape(end - start, kvheads, group, dim).permute(1, 2, 0, 3)
            scores = torch.matmul(query, key).mul_(inputs['softmax_scale'])
            if case['soft_cap']:
                scores = case['soft_cap'] * torch.tanh(scores / case['soft_cap'])
            query_positions = kvlen - qlen + torch.arange(start, end, device=inputs['q'].device)
            mask = positions[None, :] <= query_positions[:, None]
            if case['sliding_window']:
                mask &= (query_positions[:, None] - positions[None, :]) < case['sliding_window']
            scores.masked_fill_(~mask[None, None], float('-inf'))
            probabilities = torch.softmax(scores, dim=-1)
            output = torch.matmul(probabilities, value).permute(2, 0, 1, 3)
            result[query_start + start:query_start + end] = output.reshape(end - start, heads, dim)
        query_start += qlen
    torch.xpu.synchronize()
    return result


def check_output(torch, actual, expected, case):
    atol, rtol = (.375001, .15) if case['qdtype'] else (.025, .01)
    maximum = 0.0
    for start in range(0, actual.shape[0], 512):
        a = actual[start:start + 512].float()
        e = expected[start:start + 512]
        torch.testing.assert_close(a, e, atol=atol, rtol=rtol)
        maximum = max(maximum, (a - e).abs().max().item())
    return {'passed': True, 'reference': 'FP32 paged causal GQA', 'atol': atol,
            'rtol': rtol, 'max_abs_error': maximum}


class LaunchRecorder:
    def __init__(self, original, records):
        self.original, self.records = original, records

    def __getitem__(self, grid):
        launch = self.original[grid]

        def recorded(*args, **kwargs):
            names = ('BLOCK_M', 'BLOCK_Q', 'TILE_SIZE', 'IS_3D', 'NUM_SEGMENTS_PER_SEQ',
                     'num_warps', 'num_stages', 'grf_mode', 'USE_TD', 'USE_TD_QO',
                     'MASK_PARTIAL_HEAD_GROUP')
            self.records.append({'grid': list(grid), **{k: kwargs[k] for k in names if k in kwargs}})
            return launch(*args, **kwargs)

        return recorded


def set_variant(runtime, variant):
    os.environ['VLLM_TUNED_CONFIG_FOLDER'] = str(ROOT / ('profiles' if variant == 'tuned' else 'empty-configs'))
    runtime.clear_profile_cache()


def worker(case_id):
    torch, pr1, upstream, runtime = implementation()
    sys.path.insert(0, str(ROOT / 'ci/scripts/vllm/ua_tuning'))
    from tune_ci import allocate_ci
    from timing import cold_graph_timer
    cases = json.loads((ROOT / 'workloads.json').read_text())
    index, case = next((i, c) for i, c in enumerate(cases) if c['id'] == case_id)
    path = ROOT / 'cases' / f'{case_id}.json'
    if path.exists() and json.loads(path.read_text()).get('state') == 'completed':
        return
    row = {'id': case_id, 'case': case, 'state': 'checking', 'started_at': now(),
           'correctness': {}, 'coverage': {}, 'samples_ms': {v: [] for v in VARIANTS}, 'orders': []}
    with torch.inference_mode():
        inputs = allocate_ci(case, torch.device('xpu:0'), PLAN['input_seed'])
        reference = reference_attention(torch, inputs, case)
        expected_config = json.loads((ROOT / 'selection.json').read_text())[case_id]['config']
        for variant in VARIANTS:
            set_variant(runtime, variant)
            module = upstream if variant == 'upstream' else pr1
            producer, reducer, selections = [], [], []
            original_kernel, original_reducer = module.kernel_unified_attention, module.reduce_segments
            original_resolve = runtime.resolve_config

            def traced(key, device, **kwargs):
                config = original_resolve(key, device, **kwargs)
                selections.append({'static': asdict(key[0]), 'dynamic': asdict(key[1]),
                                   'eligible': kwargs.get('eligible', True),
                                   'config': asdict(config) if config is not None else None})
                return config

            try:
                module.kernel_unified_attention = LaunchRecorder(original_kernel, producer)
                module.reduce_segments = LaunchRecorder(original_reducer, reducer)
                if variant != 'upstream':
                    runtime.resolve_config = traced
                module.unified_attention(**inputs)
                torch.xpu.synchronize()
            finally:
                module.kernel_unified_attention, module.reduce_segments = original_kernel, original_reducer
                runtime.resolve_config = original_resolve
            if variant == 'tuned':
                assert len(selections) == 1 and selections[0]['eligible']
                assert selections[0]['config'] == expected_config, (case_id, selections, expected_config)
                if reducer:
                    assert producer[-1]['TILE_SIZE'] == reducer[-1]['TILE_SIZE']
            elif variant == 'heuristic':
                assert selections and selections[0]['config'] is None
            row['coverage'][variant] = {'lookups': selections, 'producer': producer, 'reducer': reducer}
            row['correctness'][variant] = check_output(torch, inputs['out'], reference, case)
            write(path, row)
        del reference
        gc.collect()
        torch.xpu.empty_cache()
        # All variants are compiled and warmed before any reported measurement.
        for variant in VARIANTS:
            set_variant(runtime, variant)
            module = upstream if variant == 'upstream' else pr1
            for _ in range(2):
                module.unified_attention(**inputs)
        torch.xpu.synchronize()
        row['state'] = 'measuring'
        for round_index in range(PLAN['num_rounds']):
            offset = (round_index + index) % len(VARIANTS)
            order = VARIANTS[offset:] + VARIANTS[:offset]
            row['orders'].append(order)
            for variant in order:
                set_variant(runtime, variant)
                module = upstream if variant == 'upstream' else pr1
                milliseconds = cold_graph_timer(lambda: module.unified_attention(**inputs),
                                                torch.device('xpu:0'), PLAN['warmup_ms'], PLAN['rep_ms'])
                row['samples_ms'][variant].append(milliseconds)
                write(path, row)
                write(ROOT / 'measurement-progress.json', {'case': case_id, 'round': round_index + 1,
                      'num_rounds': PLAN['num_rounds'], 'variant': variant, 'updated_at': now()})
        row.update(state='completed', finished_at=now(),
                   median_ms={v: statistics.median(t) for v, t in row['samples_ms'].items()})
        write(path, row)
        print('CASE_COMPLETE', case_id, row['median_ms'], flush=True)


def stop(signum, frame):
    if active is not None and active.poll() is None:
        os.killpg(active.pid, signal.SIGTERM)
    raise SystemExit(128 + signum)


def aggregate(cases, failures):
    rows = []
    for case in cases:
        p = ROOT / 'cases' / f'{case["id"]}.json'
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        if data['state'] != 'completed':
            continue
        cfg = data['coverage']['tuned']['lookups'][0]['config']
        latency = data['median_ms']
        qlens, kvlens = zip(*case['seq_lens'])
        def cv(variant):
            times = data['samples_ms'][variant]
            return statistics.stdev(times) / statistics.mean(times) * 100
        rows.append({'set': 'CI benchmarks, FP8' if case['qdtype'] else 'CI benchmarks, BF16',
                     'model': f'{case["q_heads"]}q/{case["k_heads"]}kv', 'id': case['id'],
                     'G': case['q_heads'] // case['k_heads'], 'block': case['block_size'],
                     'dtype': 'fp8' if case['qdtype'] else 'bf16', 'window': case['sliding_window'] or '-',
                     'num_blocks': case['num_blocks'], 'seqs': len(qlens), 'q_tokens': sum(qlens),
                     'max_q': max(qlens), 'max_kv': max(kvlens),
                     'path': '3D' if data['coverage']['tuned']['lookups'][0]['dynamic']['is_3d'] else '2D',
                     'main_us': latency['upstream'] * 1000, 'heur_us': latency['heuristic'] * 1000,
                     'tuned_us': latency['tuned'] * 1000, 'tuned_vs_main': latency['tuned'] / latency['upstream'],
                     'cv_main_pct': cv('upstream'), 'cv_heur_pct': cv('heuristic'), 'cv_tuned_pct': cv('tuned'),
                     'BLOCK_M': cfg['block_m'], 'TILE': cfg['tile_size'], 'warps': cfg['num_warps'],
                     'stages': cfg['num_stages'], 'grf_mode': cfg['grf_mode'],
                     'err_main': data['correctness']['upstream']['max_abs_error'],
                     'err_heur': data['correctness']['heuristic']['max_abs_error'],
                     'err_tuned': data['correctness']['tuned']['max_abs_error'],
                     'pass': all(x['passed'] for x in data['correctness'].values())})
    if rows:
        with (ROOT / 'raw_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    sections = {}
    for dtype in ('bf16', 'fp8'):
        group = [r for r in rows if r['dtype'] == dtype]
        if not group:
            continue
        ratio = math.exp(statistics.mean(math.log(r['tuned_vs_main']) for r in group))
        heuristic = math.exp(statistics.mean(math.log(r['heur_us'] / r['main_us']) for r in group))
        tuned_heuristic = math.exp(statistics.mean(math.log(r['tuned_us'] / r['heur_us']) for r in group))
        sections[dtype] = {'cases': len(group), 'geomean_latency_reduction_vs_upstream_pct': (1 - ratio) * 100,
                          'geomean_latency_reduction_vs_heuristic_pct': (1 - tuned_heuristic) * 100,
                          'heuristic_latency_change_vs_upstream_pct': (heuristic - 1) * 100,
                          'improved_over_5pct': sum(r['tuned_vs_main'] < .95 for r in group),
                          'regressed_over_5pct': sum(r['tuned_vs_main'] > 1.05 for r in group)}
    summary = {'state': 'completed' if not failures and len(rows) == len(cases) else 'failed',
               'finished_at': now(), 'cases': len(rows), 'total_cases': len(cases),
               'num_rounds': PLAN['num_rounds'], 'sections': sections,
               'variant_correctness_checks': sum(3 for r in rows if r['pass']),
               'profile_hits': len(rows), 'profile_fallbacks': 0, 'failures': failures,
               'regressions_over_5pct': [r for r in rows if r['tuned_vs_main'] > 1.05],
               'pr1_revision': PLAN['attention_pr1_revision'], 'upstream_revision': PLAN['upstream_attention_revision'],
               'profile_tuning_revision': PLAN['profile_tuning_revision'], 'full_head_groups': True,
               'raw_results': str(ROOT / 'raw_results.csv')}
    write(ROOT / 'summary.json', summary)
    return summary


def controller():
    global active
    lock = (ROOT / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    cases = json.loads((ROOT / 'workloads.json').read_text())
    first = [next(c for c in cases if c['qdtype'] is None), next(c for c in cases if c['qdtype'] is not None)]
    order = first + [c for c in cases if c['id'] not in {x['id'] for x in first}]
    failures = []
    completed = 0
    for index, case in enumerate(order):
        write(ROOT / 'progress.json', {'state': 'running', 'pid': os.getpid(), 'current_case': case['id'],
              'case_index': index + 1, 'total_cases': len(cases), 'completed_cases': completed,
              'failed_cases': failures, 'num_rounds': PLAN['num_rounds'], 'updated_at': now()})
        with (ROOT / 'logs' / f'{case["id"]}.log').open('a') as log:
            active = subprocess.Popen([sys.executable, str(ROOT / 'run.py'), '--case', case['id']],
                                     cwd=ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write(ROOT / 'worker.json', {'pid': active.pid, 'case': case['id'], 'started_at': now()})
            try:
                code = active.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGTERM)
                try:
                    active.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(active.pid, signal.SIGKILL)
                    active.wait()
                code = 124
            active = None
        if code:
            failures.append({'id': case['id'], 'exit_code': code, 'log': str(ROOT / 'logs' / f'{case["id"]}.log')})
        else:
            completed += 1
    summary = aggregate(cases, failures)
    write(ROOT / 'progress.json', {k: v for k, v in summary.items() if k not in ('sections', 'regressions_over_5pct')})
    print('FINISHED', json.dumps(summary), flush=True)
    if summary['state'] != 'completed':
        raise RuntimeError(f'Comparison incomplete: {len(failures)} case failures')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case')
    args = parser.parse_args()
    try:
        worker(args.case) if args.case else controller()
    except Exception as error:
        if not args.case:
            write(ROOT / 'failure.json', {'error': str(error), 'traceback': traceback.format_exc(), 'at': now()})
        raise
