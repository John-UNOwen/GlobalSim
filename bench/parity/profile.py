#!/usr/bin/env python
"""Profile the native app-like workload single-threaded and attribute time.

Builds profile_native (an in-process sampler, because samply/xperf need
administrator rights here), runs it over corpus setups, and reports:
  - top functions by self and inclusive share
  - a phase split: every sample is attributed to the deepest stack frame that
    matches a phase, so the phases sum to 100%

  python bench/parity/profile.py --label baseline [--engine <dir>] [--seconds 20]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

CARGO = os.path.join(os.environ['USERPROFILE'], '.cargo', 'bin', 'cargo.exe')

WORKLOADS = [
    {'id': 'mob-10504-compact', 'setup': 'mob-00', 'mode': 'compact', 'seconds': 20, 'track': 'first', 'second': -1},
    {'id': 'mob-10506-compact', 'setup': 'mob-01', 'mode': 'compact', 'seconds': 12, 'track': 'first', 'second': -1},
    {'id': 'v77-example-run-json', 'setup': 'example-v77-race', 'mode': 'run_json', 'seconds': 10, 'track': '', 'second': -1},
]

# Leaf-first classification. The first matching pattern wins, so a specific
# function beats the module it lives in.
PHASES = [
    ('output encoding', ['binary_replay', 'compact_record', 'packet_field', 'packet_f64', 'sample_tail',
                         'spurt_plan_point', 'spurt_heals', 'hp_empty_point', 'first_hp',
                         'serde_json', 'json::to_string_into', 'json::write_string', 'json::write_number',
                         'alloc::fmt', 'fmt::format_inner', 'alloc::string::impl']),
    ('frame capture', ['run_race::closure$21', 'spec_extend', 'ReplayFrame', 'push_frame', 'snapshot',
                       'replay_frames', 'memmove', 'memcpy']),
    ('per-seed setup', ['race_solver_builder', 'build_skill_data', 'new_builder', 'retail_initialization',
                        'preparedinitialization', 'retail_geometry::coursegeometry::load', 'sample_trigger',
                        'race_solver::impl$3::new', 'race_solver::racesolver::new']),
    ('skills', ['process_skill_priority', 'fire_pending_skill', 'activate_skill', 'apply_activation',
                'expire_skill_effects', 'start_expired_skill_cooldowns', 'pending', 'cooldown',
                'call_activate_hook', 'call_deactivate_hook', 'activation_conditions', 'sample_policy',
                'skill_targets', 'cache_skill_activations', 'additional', 'effect', 'skill']),
    ('physics / hp / spurt', ['retail_physics', 'hp_policy', 'retail_spurt', 'conserve_power', 'rushing',
                              'retail_states', 'retail_sections', 'retailruntimeconfig',
                              'step_forward_retail', 'prepare_retail_tick', 'retail_position_keep',
                              'coursegeometry::position']),
    ('lane / overtaking', ['retail_lane', 'overtaking', 'lane_selection', 'resolve_overlaps',
                           'update_dueling', 'dueling', 'passingsnapshot', 'collect_nearby', 'update_targets',
                           'retail_lane_context']),
    ('field update / pacemaker', ['race_field::racefield::update', 'pacemaker', 'resort_by_position',
                                  'distance_to_behind', 'retail_sort', 'comparison_sort', 'race_field']),
    ('tick loop other', ['race_field::racefield::step_all', 'run_race', 'step_field_conditions', 'step_all']),
    ('allocator / memory', ['rtlallocateheap', 'rtlfreeheap', 'rtlreallocateheap', 'memchr', 'memcmp',
                            'process_heap_alloc', 'ntallocatevirtualmemory', 'zwfreevirtualmemory',
                            'virtualmemory', 'heap']),
]


def classify(name):
    lowered = name.lower()
    for phase, patterns in PHASES:
        for pattern in patterns:
            if pattern.lower() in lowered:
                return phase
    return 'other'


def build(engine, label):
    build_dir = os.path.join(common.HERE, 'build', 'profile_native', label)
    os.makedirs(os.path.join(build_dir, 'src'), exist_ok=True)
    shutil.copy2(os.path.join(common.HERE, 'rust', 'profile_native', 'src', 'main.rs'),
                 os.path.join(build_dir, 'src', 'main.rs'))
    template = open(os.path.join(common.HERE, 'rust', 'profile_native', 'Cargo.toml.in'), encoding='utf-8').read()
    with open(os.path.join(build_dir, 'Cargo.toml'), 'w', encoding='utf-8') as handle:
        handle.write(template.replace('__ENGINE__', os.path.abspath(engine).replace('\\', '/')))
    wrapper = os.path.join(build_dir, 'wrapper_compact.rs')
    extracted = subprocess.run(
        [sys.executable, os.path.join(common.HERE, 'extract_wrapper.py'),
         '--app-repo', os.environ['UMALATOR_APP'], '--ref', 'WORKTREE', '--out', wrapper],
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    if extracted.returncode != 0:
        raise RuntimeError('wrapper extraction failed: ' + extracted.stderr)
    env = dict(os.environ)
    env['GLOBALSIM_WRAPPER_COMPACT'] = wrapper
    env['PATH'] = os.path.join(os.environ['USERPROFILE'], '.cargo', 'bin') + os.pathsep + env.get('PATH', '')
    built = subprocess.run([CARGO, 'build', '--release', '--manifest-path', os.path.join(build_dir, 'Cargo.toml')],
                           capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)
    if built.returncode != 0:
        raise RuntimeError('profile_native build failed:\n' + built.stderr[-3000:])
    return os.path.join(build_dir, 'target', 'release', 'profile_native.exe')


def first_skill(corpus, setup_id):
    setup = corpus[setup_id]
    request = common.resolve_request(setup)
    player = request['horses'][request.get('playerHorseIndex', 0)]
    for entry in player.get('skills') or []:
        return str(entry if isinstance(entry, str) else entry.get('skillId', ''))
    return ''


def analyse(result):
    samples = max(1, result['samples'])
    phases = {}
    for signature in result['signatures']:
        phase = 'other'
        for name in signature['frames']:
            candidate = classify(name)
            if candidate != 'other':
                phase = candidate
                break
        phases[phase] = phases.get(phase, 0) + signature['count']
    phase_rows = sorted(((name, 100.0 * count / samples) for name, count in phases.items()),
                        key=lambda row: -row[1])
    lines = result.get('lines', [])
    by_function = {}
    for row in lines:
        by_function.setdefault(row['name'], []).append(row)
    hot_lines = [{'name': name, 'lines': by_function[name][:6]}
                 for name in (row['name'] for row in result['self'][:6]) if name in by_function]
    focus = ('memchr', 'rtlallocateheap', 'rtlfreeheap', 'memmove', 'memcpy', 'serde_json',
             'json::parse', 'rtlreallocateheap')
    focus_callers = [row for row in result.get('callers', [])
                     if any(pattern in row['callee'].lower() for pattern in focus)][:10]
    return {
        'phase_pct': [{'name': name, 'pct': round(pct, 2)} for name, pct in phase_rows],
        'self_top25': result['self'][:25],
        'inclusive_top25': result['inclusive'][:25],
        'hot_lines': hot_lines,
        'focus_callers': focus_callers,
        'line_top': lines[:20],
    }


def slim(raw):
    """Keep the artifact reviewable: the raw signature list is reproducible."""
    total = sum(signature['count'] for signature in raw['signatures'])
    return {
        'mode': raw['mode'],
        'samples': raw['samples'],
        'seconds': raw['seconds'],
        'races': raw['races'],
        'self': raw['self'][:60],
        'inclusive': raw['inclusive'][:60],
        'lines': raw.get('lines', [])[:80],
        'callers': raw.get('callers', [])[:80],
        'signatures': len(raw['signatures']),
        'signature_samples': total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', default=common.REPO)
    parser.add_argument('--label', default='baseline')
    parser.add_argument('--app-repo', default=os.environ.get('UMALATOR_APP', ''))
    parser.add_argument('--seconds', type=float, default=0)
    parser.add_argument('--rate', type=float, default=500)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    if not args.app_repo:
        parser.error('--app-repo is required (or set UMALATOR_APP)')
    os.environ['UMALATOR_APP'] = args.app_repo
    setups = common.load_setups()
    work = os.path.join(common.HERE, 'build', 'profile', args.label)
    os.makedirs(work, exist_ok=True)
    exe = build(args.engine, args.label)
    geometry = os.path.join(common.REPO, 'data', 'course_geometry')
    report = {'label': args.label, 'engine': os.path.abspath(args.engine), 'workloads': []}
    for workload in WORKLOADS:
        setup = setups[workload['setup']]
        request = common.resolve_request(setup)
        request_path = os.path.join(work, workload['id'] + '.json')
        with open(request_path, 'w', encoding='utf-8') as handle:
            handle.write(json.dumps(request, separators=(',', ':')))
        table = common.TABLE_PATHS[setup['table']] if setup.get('table') else None
        seconds = args.seconds or workload['seconds']
        command = [exe, '--request', request_path, '--mode', workload['mode'],
                   '--geometry-dir', geometry, '--seconds', str(seconds), '--rate', str(args.rate),
                   '--track', first_skill(setups, workload['setup']) if workload['track'] == 'first' else '',
                   '--second', str(workload['second']),
                   '--distance', str(setup.get('distance') or 0)]
        if table:
            command += ['--table', table]
        print(f"  profiling {workload['id']} ({workload['mode']}, {seconds:.0f}s)", flush=True)
        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                                timeout=int(seconds) + 300)
        if result.returncode != 0:
            raise RuntimeError(f"profile failed for {workload['id']}: {result.stderr[-2000:]}")
        if result.stderr.strip():
            print('  sampler stderr: ' + result.stderr.strip()[:400], flush=True)
        raw = json.loads(result.stdout)
        raw['id'] = workload['id']
        raw['setup'] = workload['setup']
        raw['engine'] = os.path.abspath(args.engine)
        entry = {'id': workload['id'], 'setup': workload['setup'], 'mode': workload['mode'],
                 'seconds': seconds, 'raw': slim(raw), 'analysis': analyse(raw)}
        report['workloads'].append(entry)
        print(f"    {raw['samples']} samples, {raw['races']} races", flush=True)
        for row in entry['analysis']['phase_pct']:
            print(f"    {row['name']:26s} {row['pct']:6.2f}%", flush=True)
        for group in entry['analysis']['hot_lines']:
            joined = ', '.join(f"{row['file'].rsplit('/', 1)[-1]}:{row['line']} {row['pct']:.2f}%"
                               for row in group['lines'] if row['file'])
            if joined:
                print(f"    lines {group['name'].split('::')[-1][:30]:30s} {joined}", flush=True)
        for row in entry['analysis']['focus_callers']:
            print(f"    caller {row['callee'].split('::')[-1][:26]:26s} <- "
                  f"{row['caller'].split('::')[-1][:40]:40s} {row['pct']:5.2f}%", flush=True)
    out = args.out or os.path.join(common.HERE, 'artifacts', 'profile', args.label + '.json')
    common.write_report(out, report)
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

