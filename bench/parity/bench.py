#!/usr/bin/env python
"""Baseline speed for the app's workload, native and in real wasm.

Measures, on this machine and single-threaded:
  native   prepared `run_reduced` / `run`, numeric packets and JSON, plus the
           wrapper's compact path, through bench_native (output buffers reused)
  worker   the persistent stdin worker, results-only and full frames
  wasm     the real wasm pkg in Node calling run_compact / run

Every workload is built from a corpus setup, so the requests are the same bytes
the parity stages use. Seeds are fixed, so the numbers are reproducible.

  python bench/parity/bench.py --label baseline [--engine <dir>] [--no-wasm]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import wasm_pkg

CARGO = os.path.join(os.environ['USERPROFILE'], '.cargo', 'bin', 'cargo.exe')
NODE = 'node'

# App-like fields first: the mob preset (8 runners, 22 skills each) plus one
# player, and the validated v77 example. retail-13 is the 18-runner field.
NATIVE_WORKLOADS = [
    {'id': 'mob-10504-9r', 'setup': 'mob-00', 'seeds': 80,
     'modes': ['run_json', 'run_binary', 'reduced_binary', 'reduced_json', 'compact', 'compact_field']},
    {'id': 'mob-10506-9r', 'setup': 'mob-01', 'seeds': 80,
     'modes': ['run_json', 'run_binary', 'reduced_binary', 'reduced_json', 'compact']},
    {'id': 'retail-18r', 'setup': 'retail-13', 'seeds': 40,
     'modes': ['run_json', 'run_binary', 'reduced_binary', 'compact']},
    {'id': 'v77-example-9r', 'setup': 'example-v77-race', 'seeds': 80,
     'modes': ['run_json', 'run_binary', 'reduced_binary', 'compact']},
]

WORKER_WORKLOADS = [
    {'id': 'mob-10504-9r', 'setup': 'mob-00', 'seeds': 60, 'omit_frames': True},
    {'id': 'mob-10504-9r', 'setup': 'mob-00', 'seeds': 30, 'omit_frames': False},
    {'id': 'v77-example-9r', 'setup': 'example-v77-race', 'seeds': 60, 'omit_frames': True},
    {'id': 'v77-example-9r', 'setup': 'example-v77-race', 'seeds': 30, 'omit_frames': False},
    {'id': 'retail-18r', 'setup': 'retail-13', 'seeds': 40, 'omit_frames': True},
]

WASM_WORKLOADS = [
    {'id': 'mob-10504-9r', 'setup': 'mob-00', 'seeds': 40, 'mode': 'compact'},
    {'id': 'mob-10506-9r', 'setup': 'mob-01', 'seeds': 40, 'mode': 'compact'},
    {'id': 'v77-example-9r', 'setup': 'example-v77-race', 'seeds': 20, 'mode': 'run'},
]


def seeds_for(count, start=1000003):
    out = []
    value = start
    for index in range(count):
        value = (value * 7919 + 104729) % (2 ** 31 - 1)
        out.append(value if index % 3 else -value)
    return out


def build_bench_native(engine, label):
    build = os.path.join(common.HERE, 'build', 'bench_native', label)
    os.makedirs(os.path.join(build, 'src'), exist_ok=True)
    shutil.copy2(os.path.join(common.HERE, 'rust', 'bench_native', 'src', 'main.rs'),
                 os.path.join(build, 'src', 'main.rs'))
    template = open(os.path.join(common.HERE, 'rust', 'bench_native', 'Cargo.toml.in'), encoding='utf-8').read()
    with open(os.path.join(build, 'Cargo.toml'), 'w', encoding='utf-8') as handle:
        handle.write(template.replace('__ENGINE__', os.path.abspath(engine).replace('\\', '/')))
    wrapper = os.path.join(build, 'wrapper_compact.rs')
    result = subprocess.run([sys.executable, os.path.join(common.HERE, 'extract_wrapper.py'),
                             '--app-repo', os.environ['UMALATOR_APP'], '--ref', 'WORKTREE', '--out', wrapper],
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode != 0:
        raise RuntimeError('wrapper extraction failed: ' + result.stderr)
    env = dict(os.environ)
    env['GLOBALSIM_WRAPPER_COMPACT'] = wrapper
    env['PATH'] = os.path.join(os.environ['USERPROFILE'], '.cargo', 'bin') + os.pathsep + env.get('PATH', '')
    built = subprocess.run([CARGO, 'build', '--release', '--manifest-path', os.path.join(build, 'Cargo.toml')],
                           capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)
    if built.returncode != 0:
        raise RuntimeError('bench_native build failed:\n' + built.stderr[-3000:])
    return os.path.join(build, 'target', 'release', 'bench_native.exe')


def write_request(work, setup_id, setups):
    setup = setups[setup_id]
    request = common.resolve_request(setup)
    request['retainAllFrames'] = True
    path = os.path.join(work, setup_id + '.json')
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(request, separators=(',', ':')))
    return path, setup


def native_bench(exe, work, workloads, setups, reps):
    rows = []
    for workload in workloads:
        request_path, setup = write_request(work, workload['setup'], setups)
        seeds = seeds_for(workload['seeds'])
        seeds_path = os.path.join(work, workload['id'] + '-seeds.txt')
        with open(seeds_path, 'w', encoding='utf-8') as handle:
            handle.write('\n'.join(str(seed) for seed in seeds))
        table = common.TABLE_PATHS[setup['table']] if setup.get('table') else None
        geometry = os.path.join(common.REPO, 'data', 'course_geometry')
        track = ''
        player = common.resolve_request(setup).get('playerHorseIndex', 0)
        player_skills = common.resolve_request(setup)['horses'][player].get('skills') or []
        if player_skills:
            entry = player_skills[0]
            track = str(entry if isinstance(entry, str) else entry.get('skillId', ''))
        distance = setup.get('distance') or 0
        for mode in workload['modes']:
            command = [exe, '--request', request_path, '--seeds', seeds_path, '--mode', mode,
                       '--geometry-dir', geometry, '--reps', str(reps), '--warmup', '5',
                       '--track', track, '--second', '1', '--distance', str(distance)]
            if table:
                command += ['--table', table]
            result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=1800)
            if result.returncode != 0:
                raise RuntimeError(f'bench_native {mode} failed: {result.stderr[-2000:]}')
            row = json.loads(result.stdout.strip().split('\n')[-1])
            row['workload'] = workload['id']
            rows.append(row)
            print(f"  native {workload['id']:16s} {mode:15s} mean {row['mean_ms']:8.2f} ms  "
                  f"median {row['median_ms']:8.2f}  p10 {row['p10_ms']:8.2f}  p90 {row['p90_ms']:8.2f}  "
                  f"allocs/seed {row['allocs_per_seed']:9.0f}", flush=True)
    return rows


def worker_bench(exe, work, workloads, setups):
    rows = []
    for workload in workloads:
        setup = setups[workload['setup']]
        request = common.resolve_request(setup)
        table = common.table_text(setup)
        seeds = seeds_for(workload['seeds'])
        worker = common.Worker(exe, 'json')
        try:
            for seed in seeds[:3]:
                worker.send(common.worker_line({'seeds': [seed], 'retain_all_frames': None,
                                                'omit_frames': workload['omit_frames']}, setup, request, table))
                worker.reply(600)
            times = []
            for seed in seeds[3:]:
                case = {'seeds': [seed], 'retain_all_frames': None, 'omit_frames': workload['omit_frames']}
                line = common.worker_line(case, setup, request, table)
                started = common.now()
                worker.send(line)
                worker.reply(600)
                times.append((common.now() - started) * 1000)
            batch_case = {'seeds': seeds[3:], 'retain_all_frames': None, 'omit_frames': workload['omit_frames']}
            started = common.now()
            worker.send(common.worker_line(batch_case, setup, request, table))
            for _ in range(len(seeds) - 3):
                worker.reply(600)
            batch_ms = (common.now() - started) * 1000
        finally:
            worker.close()
        times.sort()
        n = len(times)
        mean = sum(times) / n
        row = {
            'workload': workload['id'], 'omit_frames': workload['omit_frames'], 'n': n,
            'single_mean_ms': mean, 'single_median_ms': times[n // 2],
            'single_p10_ms': times[max(0, int(n * 0.1))], 'single_p90_ms': times[min(n - 1, int(n * 0.9))],
            'single_stdev_ms': (sum((value - mean) ** 2 for value in times) / n) ** 0.5,
            'batch_mean_ms': batch_ms / (len(seeds) - 3),
        }
        rows.append(row)
        print(f"  worker {workload['id']:16s} omit={str(workload['omit_frames']):5s} "
              f"single mean {row['single_mean_ms']:8.2f} ms  batch mean {row['batch_mean_ms']:8.2f} ms", flush=True)
    return rows


def wasm_bench(app_repo, engine, work, workloads, setups, pkg):
    rows = []
    for workload in workloads:
        request_path, setup = write_request(work, workload['setup'], setups)
        table = common.TABLE_PATHS[setup['table']] if setup.get('table') else None
        request = common.resolve_request(setup)
        player = request.get('playerHorseIndex', 0)
        skills = request['horses'][player].get('skills') or []
        track = ''
        if skills:
            entry = skills[0]
            track = str(entry if isinstance(entry, str) else entry.get('skillId', ''))
        config = {
            'pkgDir': pkg,
            'geometryDir': os.path.join(common.REPO, 'data', 'course_geometry'),
            'requestPath': request_path,
            'tableFile': table,
            'mode': workload['mode'],
            'track': track,
            'second': 1,
            'distance': setup.get('distance') or 0,
            'seeds': seeds_for(workload['seeds']),
        }
        config_path = os.path.join(work, workload['id'] + '-wasm.json')
        with open(config_path, 'w', encoding='utf-8') as handle:
            json.dump(config, handle)
        result = subprocess.run([NODE, os.path.join(common.HERE, 'node', 'wasm_bench.mjs'), config_path],
                                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600)
        if result.returncode != 0:
            raise RuntimeError('wasm bench failed: ' + result.stderr[-2000:])
        row = json.loads(result.stdout.strip().split('\n')[-1])
        row['workload'] = workload['id']
        rows.append(row)
        print(f"  wasm   {workload['id']:16s} {workload['mode']:8s} mean {row['mean_ms']:8.2f} ms  "
              f"median {row['median_ms']:8.2f}  p90 {row['p90_ms']:8.2f}  prep {row['prepare_ms']:.1f} ms", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', default=common.REPO)
    parser.add_argument('--label', default='baseline')
    parser.add_argument('--app-repo', default=os.environ.get('UMALATOR_APP', ''))
    parser.add_argument('--reps', type=int, default=2)
    parser.add_argument('--no-wasm', action='store_true')
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    if not args.app_repo:
        parser.error('--app-repo is required (or set UMALATOR_APP)')
    os.environ['UMALATOR_APP'] = args.app_repo
    setups = common.load_setups()
    work = os.path.join(common.HERE, 'build', 'bench', args.label)
    os.makedirs(work, exist_ok=True)

    report = {'label': args.label, 'engine': os.path.abspath(args.engine), 'reps': args.reps}
    print('--- build bench_native', flush=True)
    native_exe = build_bench_native(args.engine, args.label)
    print('--- native prepared API', flush=True)
    report['native'] = native_bench(native_exe, work, NATIVE_WORKLOADS, setups, args.reps)
    print('--- persistent worker', flush=True)
    worker_exe = os.path.join(args.engine, 'target', 'release', 'race_engine_rs_v2.exe')
    if os.path.exists(worker_exe):
        report['worker'] = worker_bench(worker_exe, work, WORKER_WORKLOADS, setups)
    else:
        report['worker'] = []
        print('  (worker exe missing, skipped)', flush=True)
    if not args.no_wasm:
        print('--- wasm pkg in Node', flush=True)
        pkg = wasm_pkg.build(args.app_repo, args.engine, label=args.label, force=args.rebuild)
        report['wasm'] = wasm_bench(args.app_repo, args.engine, work, WASM_WORKLOADS, setups, pkg)
    out = args.out or os.path.join(common.HERE, 'artifacts', 'bench', args.label + '.json')
    common.write_report(out, report)
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())


