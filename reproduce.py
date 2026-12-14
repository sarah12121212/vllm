#!/usr/bin/env python3
"""Verify recorded B580 results or stage and run the historical experiments."""

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RECORDED = HERE / 'recorded'
REVISIONS = {
    'kernel_source': 'f363c5dec3ee3d18f10adcff376dd1be4648a25d',
    'serving_source': '53be3212d65538cb5ce02b1792baf2d0a856a105',
    'baseline_source': '9b2d6eb3461a28fe0309df343b612149db523a05',
}


def read(path):
    return json.loads(path.read_text())


def verify():
    manifest = read(HERE / 'SHA256SUMS.json')
    for name, expected in manifest.items():
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Hash mismatch: {name}')
    kernel = RECORDED / 'kernel-comparison'
    with (kernel / 'raw_results.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 97
    reductions = {}
    for dtype, count in (('bf16', 87), ('fp8', 10)):
        group = [row for row in rows if row['dtype'] == dtype]
        assert len(group) == count
        reduction = 100 * (1 - math.exp(statistics.mean(
            math.log(float(row['tuned_us']) / float(row['main_us'])) for row in group)))
        expected = read(kernel / 'summary.json')['sections'][dtype]
        assert math.isclose(reduction, expected['geomean_latency_reduction_vs_upstream_pct'], abs_tol=1e-10)
        reductions[dtype] = reduction
    checks = 0
    hits = 0
    for row in rows:
        case = read(kernel / 'cases' / f'{row["id"]}.json')
        assert case['state'] == 'completed'
        assert all(item['passed'] for item in case['correctness'].values())
        assert all(len(samples) == 3 for samples in case['samples_ms'].values())
        checks += len(case['correctness'])
        lookups = case['coverage']['tuned']['lookups']
        assert lookups and all(item['config'] is not None for item in lookups)
        hits += 1
    assert checks == 291 and hits == 97
    serving = RECORDED / 'serving'
    raw = list((serving / 'evaluation/results').glob('*.json'))
    assert len(raw) == 81
    results = [read(path) for path in raw]
    assert all(row['completed'] == 8 and row.get('failed', 0) == 0 for row in results)
    assert sum(row['completed'] for row in results) == 648
    summary = read(serving / 'evaluation/summary.json')
    for row in summary:
        for variant in ('upstream', 'port_heuristic', 'port_tuned'):
            rounds = [read(serving / 'evaluation/results' / f'{variant}-{row["workload"]}-r{index}.json')
                      for index in (1, 2, 3)]
            for metric, value in row[variant].items():
                assert value == statistics.median(item[metric] for item in rounds)
    for folder, expected in (('kernel-comparison/profiles', 58), ('serving/configs', 14)):
        profiles = [read(path) for path in (RECORDED / folder).glob('*.json')]
        assert sum(len(profile['entries']) for profile in profiles) == expected
        assert all('heads_per_program' not in entry['config'] for profile in profiles for entry in profile['entries'])
    print(json.dumps({'recorded_files_verified': len(manifest), 'kernel_cases': len(rows),
                      'kernel_reference_checks': checks, 'kernel_profile_hits': hits,
                      'kernel_latency_reduction_pct': reductions,
                      'serving_benchmarks': len(raw), 'timed_requests': 648}, indent=2))


def copy_files(source, target):
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))


def relocate(path, replacements):
    text = path.read_text()
    for old, new in replacements:
        if old not in text:
            raise ValueError(f'Relocation anchor missing in {path.name}: {old}')
        text = text.replace(old, new)
    ast.parse(text)
    path.write_text(text)


def prepare(args):
    verify()
    paths = {}
    for name, revision in REVISIONS.items():
        path = getattr(args, name)
        if path is None:
            raise ValueError(f'prepare requires --{name.replace("_", "-")}')
        path = path.resolve()
        actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=path, text=True).strip()
        if actual != revision or dirty:
            raise ValueError(f'{name} must be a clean checkout at {revision}, found {actual}')
        paths[name] = str(path)
    if args.model is None or not (args.model / 'config.json').is_file():
        raise ValueError('prepare requires --model pointing to the downloaded Qwen3-4B checkpoint')
    paths['model'] = str(args.model.resolve())
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for name, profiles in (('kernel-tuning', 'configs'), ('kernel-comparison', 'profiles')):
        source, target = RECORDED / name, root / name
        target.mkdir()
        for filename in ('run.py', 'timing.py', 'plan.json', 'workloads.json'):
            shutil.copyfile(source / filename, target / filename)
        for folder in ('snapshot', 'ci'):
            copy_files(source / folder, target / folder)
        for folder in ('cases', 'logs', 'empty-configs'):
            (target / folder).mkdir()
        if name == 'kernel-comparison':
            copy_files(source / profiles, target / profiles)
            shutil.copyfile(source / 'selection.json', target / 'selection.json')
        else:
            (target / profiles).mkdir()
    source, target = RECORDED / 'serving', root / 'serving'
    target.mkdir()
    for filename in ('common.py', 'tune_local.py', 'local_worker.py', 'evaluate.py', 'coverage.py'):
        shutil.copyfile(source / filename, target / filename)
    for folder in ('configs', 'hook', 'shared'):
        copy_files(source / folder, target / folder)
    shutil.copyfile(source / 'workloads.json', target / 'recorded-workloads.json')
    for folder in ('tuning', 'logs', 'empty-configs', 'trace', 'coverage-trace'):
        (target / folder).mkdir()
    common = [
        ("Path('/tmp/ua-cuda-tuner-xpu-runtime-20261210/pr1')", f'Path({paths["serving_source"]!r})'),
    ]
    relocate(target / 'common.py', common + [
        ("Path('/tmp/ua-e2e-b580-20261210/baseline-src')", f'Path({paths["baseline_source"]!r})'),
        ("Path('/tmp/ua-e2e-b580-20261210')", "ROOT/'shared'"),
    ])
    relocate(target / 'local_worker.py', common)
    relocate(target / 'tune_local.py', [
        ("cases=make_cases()", "cases=json.loads((ROOT/'recorded-workloads.json').read_text())['cases']"),
        ("model='/tmp/ua-e2e-huggingface/Qwen3-4B'", f'model={paths["model"]!r}'),
    ])
    relocate(target / 'evaluate.py', [
        ("Path('/tmp/ua-e2e-b580-20261210/plan.json')", "(ROOT/'shared'/'plan.json')"),
    ])
    relocate(target / 'shared/run_e2e.py', [
        ("Path('/home/sthomson/triton/Xe-Forge/worktrees/vllm-ua-offline-upstream-20261208')", f'Path({paths["serving_source"]!r})'),
        ("BASE=ROOT/'baseline-src'", f'BASE=Path({paths["baseline_source"]!r})'),
        ("Path('/tmp/ua-e2e-huggingface/Qwen3-4B')", f'Path({paths["model"]!r})'),
    ])
    (root / 'runner-env.json').write_text(json.dumps(paths, indent=2) + '\n')
    for path in root.rglob('*.py'):
        ast.parse(path.read_text())
    print(f'Prepared fresh runs in {root}; no GPU work has run.')


def run(args):
    root = args.work_dir.resolve()
    paths = read(root / 'runner-env.json')
    is_kernel = args.action.startswith('kernel-')
    folder = root / ('kernel-tuning' if args.action == 'kernel-tune' else 'kernel-comparison' if is_kernel else 'serving')
    script = {'kernel-tune': 'run.py', 'kernel-bench': 'run.py', 'serving-tune': 'tune_local.py',
              'serving-coverage': 'coverage.py', 'serving-bench': 'evaluate.py'}[args.action]
    if args.action == 'kernel-tune' and any((root / 'kernel-comparison/cases').glob('*.json')):
        raise ValueError('Use a fresh prepared workspace to retune after benchmarking.')
    if args.action == 'serving-tune' and any((root / 'serving/evaluation/results').glob('*.json')):
        raise ValueError('Use a fresh prepared workspace to retune after benchmarking.')
    env = os.environ.copy()
    source = paths['kernel_source' if is_kernel else 'serving_source']
    env.update(PYTHONPATH=str(folder) + os.pathsep + source,
               VLLM_TRITON_USE_TD='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    for name in ('UA_LOCAL_CAPTURE_DIR', 'UA_E2E_TRACE_DIR', 'VLLM_TUNED_CONFIG_FOLDER'):
        env.pop(name, None)
    # The tuning override disables loading. An empty directory also keeps the
    # serving worker's warmup independent of installed or caller-owned profiles.
    env['VLLM_TUNED_CONFIG_FOLDER'] = str(folder / 'empty-configs')
    (folder / 'empty-configs').mkdir(exist_ok=True)
    (folder / 'logs').mkdir(exist_ok=True)
    log = folder / 'logs' / f'{args.action}-controller.log'
    print(f'Running {script}; controller output: {log}', flush=True)
    with log.open('a') as stream:
        subprocess.run([sys.executable, str(folder / script)], cwd=source, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    if args.action == 'kernel-tune':
        destination = root / 'kernel-comparison'
        # Only replace the profiles in this new run, never the recorded evidence.
        for path in (destination / 'profiles').glob('*.json'):
            path.unlink()
        for path in (folder / 'configs').glob('*.json'):
            shutil.copyfile(path, destination / 'profiles' / path.name)
        shutil.copyfile(folder / 'selection.json', destination / 'selection.json')
        plan = read(destination / 'plan.json')
        plan['profile_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (destination / 'profiles').glob('*.json')}
        plan['profiles_regenerated_in_reproduction'] = True
        (destination / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(f'Completed {args.action}. Outputs: {folder}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'prepare', 'kernel-tune', 'kernel-bench',
                                           'serving-tune', 'serving-coverage', 'serving-bench'))
    parser.add_argument('--work-dir', type=Path)
    for name in REVISIONS:
        parser.add_argument('--' + name.replace('_', '-'), type=Path)
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    if args.action != 'verify' and args.work_dir is None:
        parser.error('--work-dir is required except for verify')
    if args.action == 'verify':
        verify()
    elif args.action == 'prepare':
        prepare(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
