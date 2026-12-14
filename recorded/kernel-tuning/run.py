"""Local CI-workload tuning; production tuner and repositories stay unchanged."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / 'plan.json').read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_native():
    import torch
    import vllm.v1.attention.ops as ops
    ops.__path__.insert(0, str(ROOT / 'snapshot/ops'))
    spec = importlib.util.spec_from_file_location('ci_local_native', ROOT / 'snapshot/tune_unified_attention.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    from vllm.v1.attention.ops import triton_unified_attention as attention
    assert str(ROOT / 'snapshot/ops') in attention.__file__, attention.__file__
    assert str(ROOT / 'snapshot/ops') in native.runtime.__file__, native.runtime.__file__
    from timing import cold_graph_timer
    native.benchmark_callable = cold_graph_timer
    torch.xpu.set_device(0)
    return native, torch


def validate(native, torch, inputs, config, case):
    with native.runtime.override_config(None):
        native.unified_attention(**inputs)
        torch.xpu.synchronize()
    reference = inputs['out'].clone()
    with native.runtime.override_config(native.runtime.AttentionConfig(**config)):
        native.unified_attention(**inputs)
        torch.xpu.synchronize()
    atol, rtol = (.375001, .15) if case['qdtype'] else (.025, .01)
    torch.testing.assert_close(inputs['out'], reference, atol=atol, rtol=rtol)
    return {'passed': True, 'reference': 'same clean PR1 heuristic kernel', 'atol': atol, 'rtol': rtol,
            'max_abs_error': (inputs['out'].float() - reference.float()).abs().max().item()}


def worker(case_id, verify=False):
    native, torch = load_native()
    sys.path.insert(0, str(ROOT / 'ci/scripts/vllm/ua_tuning'))
    from tune_ci import allocate_ci
    case = next(c for c in json.loads((ROOT / 'workloads.json').read_text()) if c['id'] == case_id)
    index = next(i for i, c in enumerate(json.loads((ROOT / 'workloads.json').read_text())) if c['id'] == case_id)
    path = ROOT / 'cases' / f'{case_id}.json'
    with torch.inference_mode():
        inputs = allocate_ci(case, torch.device('xpu:0'), 1729 + index)
        key = native.attention_key(inputs)
        if verify:
            selection = json.loads((ROOT / 'selection.json').read_text())[case_id]
            result = validate(native, torch, inputs, selection['config'], case)
            write(ROOT / 'cases' / f'{case_id}-validation.json', {'id': case_id, 'config': selection['config'], **result})
            return
        if path.exists():
            row = json.loads(path.read_text())
            assert row['static'] == asdict(key[0]) and row['dynamic'] == asdict(key[1])
        else:
            options = [
                {'id': native.config_id(c), 'config': c, 'status': 'pending', 'samples_ms': []}
                for c in native.candidate_configs(key[0], key[1].is_3d)
                if native.runtime.validate_config(native.runtime.AttentionConfig(**c), key[0], 'xpu')
            ]
            row = {'id': case_id, 'case': case, 'static': asdict(key[0]), 'dynamic': asdict(key[1]),
                   'options': options, 'complete': False, 'started_at': now(), 'num_rounds': PLAN['num_rounds'],
                   'input_shapes': {name: list(inputs[name].shape) for name in ('q', 'k', 'v', 'block_table')},
                   'input_strides': {name: list(inputs[name].stride()) for name in ('q', 'k', 'v', 'block_table')}}
        if row['complete']:
            return
        write(path, row)
        randomizer = random.Random(1729 + index)
        for round_index in range(PLAN['num_rounds']):
            order = [o for o in row['options'] if o['status'] in ('pending', 'ok') and len(o['samples_ms']) <= round_index]
            randomizer.shuffle(order)
            for option_index, option in enumerate(order):
                try:
                    native.time_options([option], inputs, torch.device('xpu:0'), 1729 + index,
                                        num_rounds=1, warmup_ms=PLAN['warmup_ms'], rep_ms=PLAN['rep_ms'])
                except Exception as error:
                    option.update(status='compile_or_runtime_error', error=f'{type(error).__name__}: {error}'[:4000])
                    torch.xpu.synchronize()
                    if any(s in str(error).lower() for s in ('device lost', 'out of memory', 'illegal memory', 'device-side assert')):
                        raise
                if option_index % 5 == 0 or option_index == len(order) - 1:
                    write(path, row)
                    write(ROOT / 'candidate-progress.json', {
                        'case': case_id, 'case_index': index + 1, 'total_cases': PLAN['cases'],
                        'round': round_index + 1, 'num_rounds': PLAN['num_rounds'],
                        'candidate': option_index + 1, 'round_candidates': len(order), 'updated_at': now(),
                        'successful_candidates': sum(o['status'] == 'ok' for o in row['options']),
                        'failed_candidates': sum(o['status'] not in ('ok', 'pending') for o in row['options'])})
            print('ROUND_COMPLETE', case_id, round_index + 1, flush=True)
        row['individual_winner'] = native.choose_key([row])
        row['validation'] = validate(native, torch, inputs, row['individual_winner']['config'], case)
        row.update(complete=True, finished_at=now())
        write(path, row)
        print('CASE_COMPLETE', case_id, flush=True)


active = None


def stop(signum, frame):
    if active is not None and active.poll() is None:
        os.killpg(active.pid, signal.SIGTERM)
    raise SystemExit(128 + signum)


def child(case_id, verify=False):
    global active
    command = [sys.executable, str(ROOT / 'run.py'), '--case', case_id]
    if verify:
        command.append('--verify')
    suffix = '-validation' if verify else ''
    with (ROOT / 'logs' / f'{case_id}{suffix}.log').open('a') as log:
        active = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(ROOT / 'worker.json', {'pid': active.pid, 'case': case_id, 'verify': verify, 'started_at': now()})
        try:
            result = active.wait(timeout=7200)
        except subprocess.TimeoutExpired:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait()
            result = 124
        active = None
    return result


def controller():
    lock = (ROOT / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    cases = json.loads((ROOT / 'workloads.json').read_text())
    failures = []
    completed = 0
    for index, case in enumerate(cases):
        write(ROOT / 'progress.json', {'state': 'tuning', 'pid': os.getpid(), 'current_case': case['id'],
            'case_index': index + 1, 'total_cases': len(cases), 'completed_cases': completed,
            'failed_cases': failures, 'num_rounds': PLAN['num_rounds'], 'updated_at': now()})
        code = child(case['id'])
        if code:
            failures.append({'id': case['id'], 'exit_code': code})
        else:
            completed += 1
    if failures:
        raise RuntimeError(f'Tuning cases failed; no final profiles exported: {failures}')
    native, torch = load_native()
    grouped = defaultdict(list)
    case_keys = {}
    for case in cases:
        row = json.loads((ROOT / 'cases' / f'{case["id"]}.json').read_text())
        assert row['complete']
        assert all(len(o['samples_ms']) == PLAN['num_rounds'] for o in row['options'] if o['status'] == 'ok')
        key = (native.runtime.AttentionStaticKey(**row['static']), native.runtime.AttentionDynamicKey(**row['dynamic']))
        grouped[key].append(row)
        case_keys[case['id']] = key
    winners = {key: native.choose_key(rows)['config'] for key, rows in grouped.items()}
    selection = {case['id']: {'config': winners[case_keys[case['id']]]} for case in cases}
    write(ROOT / 'selection.json', selection)
    checks = []
    for index, case in enumerate(cases):
        write(ROOT / 'progress.json', {'state': 'validating', 'pid': os.getpid(), 'completed_cases': completed,
            'total_cases': len(cases), 'validated_cases': len(checks), 'current_case': case['id'], 'updated_at': now()})
        row = json.loads((ROOT / 'cases' / f'{case["id"]}.json').read_text())
        if row['individual_winner']['config'] == selection[case['id']]['config']:
            checks.append({'id': case['id'], **row['validation']})
        else:
            code = child(case['id'], verify=True)
            if code:
                raise RuntimeError(f'Grouped winner failed validation for {case["id"]}: exit {code}')
            checks.append(json.loads((ROOT / 'cases' / f'{case["id"]}-validation.json').read_text()))
    exported = native.save_configs(winners, native.get_profile_identity('xpu:0'), ROOT / 'configs')
    result = {'state': 'completed', 'completed_cases': completed, 'total_cases': len(cases),
              'num_rounds': PLAN['num_rounds'], 'reused_cases': 0, 'validation': checks,
              'attention_revision': PLAN['attention_revision'], 'finished_at': now(), **exported}
    write(ROOT / 'summary.json', result)
    write(ROOT / 'progress.json', {k: v for k, v in result.items() if k != 'validation'})
    print('COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    try:
        worker(args.case, args.verify) if args.case else controller()
    except Exception as error:
        if not args.case:
            write(ROOT / 'failure.json', {'state': 'failed', 'error': str(error), 'traceback': traceback.format_exc(), 'at': now()})
            progress = json.loads((ROOT / 'progress.json').read_text()) if (ROOT / 'progress.json').exists() else {}
            write(ROOT / 'progress.json', {**progress, 'state': 'failed', 'error': str(error), 'updated_at': now()})
        raise
