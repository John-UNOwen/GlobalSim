#!/usr/bin/env python
"""Prepared-API parity: compare `run` and `run_reduced` outputs from
PreparedRace between the baseline and candidate engines.

Binary mode compares the complete GSIMRP01 packet (metadata JSON text plus every
float64 frame value). JSON mode compares the serialized reply text. Each case is
one prepared setup and a seed list; both engines run the same setup and seeds.

Run: python bench/parity/compare_prepared.py --baseline <prepared_ref> --candidate <prepared_ref>
        [--jobs 4] [--filter TAG] [--out report.json]
"""

import argparse
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def parse_frames(blob):
    records = []
    offset = 0
    while offset < len(blob):
        if offset + 8 > len(blob):
            raise ValueError('truncated frame length')
        length = int.from_bytes(blob[offset:offset + 8], 'little')
        offset += 8
        records.append(blob[offset:offset + length])
        offset += length
    return records


def run_ref(exe, request_path, mode, path, table_path, geometry_dir, seeds, timeout):
    cmd = [exe, '--request', request_path, '--mode', mode, '--path', path,
           '--geometry-dir', geometry_dir]
    if table_path:
        cmd += ['--table', table_path]
    stdin = '\n'.join(str(seed) for seed in seeds) + '\n'
    return subprocess.run(cmd, input=stdin.encode(), capture_output=True, timeout=timeout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--cases', default=os.path.join(common.CORPUS, 'cases.jsonl'))
    parser.add_argument('--setups', default=os.path.join(common.CORPUS, 'setups.jsonl'))
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--filter', default=None)
    parser.add_argument('--limit-fail', type=int, default=10)
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    baseline = common.find_executable(args.baseline)
    candidate = common.find_executable(args.candidate)
    setups = common.load_setups(args.setups)
    cases = common.load_cases(args.cases, kind='prepared')
    if args.filter:
        cases = [case for case in cases if args.filter in (case.get('tags') or [])]
    if not cases:
        print('no prepared cases', file=sys.stderr)
        return 2

    geometry_dir = os.path.join(common.REPO, 'data', 'course_geometry')
    work = tempfile.mkdtemp(prefix='prepared-parity-')
    request_paths = {}
    request_lock = threading.Lock()
    failures = []
    failure_lock = threading.Lock()
    counter = {'records': 0}

    def request_path_for(setup_id):
        with request_lock:
            if setup_id not in request_paths:
                request = common.resolve_request(setups[setup_id])
                request.setdefault('retainAllFrames', True)
                path = os.path.join(work, setup_id + '.json')
                with open(path, 'w', encoding='utf-8') as handle:
                    handle.write(common.json.dumps(request, separators=(',', ':')))
                request_paths[setup_id] = path
            return request_paths[setup_id]

    def check(case):
        setup = setups[case['setup']]
        request = common.resolve_request(setup)
        seeds = common.seed_list(case, request)
        path = request_path_for(case['setup'])
        table = common.TABLE_PATHS[setup['table']] if setup.get('table') else None
        mode = case['mode']
        path_mode = case['path']
        left = run_ref(baseline, path, mode, path_mode, table, geometry_dir, seeds, args.timeout)
        right = run_ref(candidate, path, mode, path_mode, table, geometry_dir, seeds, args.timeout)
        case_failures = []
        if left.returncode != 0 or right.returncode != 0:
            case_failures.append({
                'case': case['id'], 'setup': case['setup'], 'path': path_mode, 'mode': mode,
                'detail': {'kind': 'exit', 'baseline': left.returncode, 'candidate': right.returncode,
                           'baseline_stderr': left.stderr.decode('utf-8', 'replace')[-800:],
                           'candidate_stderr': right.stderr.decode('utf-8', 'replace')[-800:]},
            })
        else:
            left_records = parse_frames(left.stdout)
            right_records = parse_frames(right.stdout)
            if len(left_records) != len(seeds) or len(right_records) != len(seeds):
                case_failures.append({
                    'case': case['id'], 'setup': case['setup'], 'path': path_mode, 'mode': mode,
                    'detail': {'kind': 'record-count', 'seeds': len(seeds),
                               'baseline': len(left_records), 'candidate': len(right_records)},
                })
            for index in range(min(len(left_records), len(right_records))):
                if left_records[index] != right_records[index]:
                    case_failures.append({
                        'case': case['id'], 'setup': case['setup'], 'path': path_mode, 'mode': mode,
                        'seed_index': index, 'seed': seeds[index],
                        'detail': common.diff_reply(left_records[index], right_records[index], mode),
                    })
                    break
            with failure_lock:
                counter['records'] += len(seeds)
        if case_failures:
            with failure_lock:
                failures.extend(case_failures)
                if len(failures) > args.limit_fail:
                    failures[:] = failures[:args.limit_fail]
        return len(case_failures)

    started = common.now()
    print(f'prepared parity: {len(cases)} cases, {args.jobs} jobs, baseline={baseline}, candidate={candidate}',
          flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(check, cases))
    elapsed = common.now() - started

    failures = failures[:args.limit_fail]
    report = {
        'stage': 'prepared',
        'baseline': baseline,
        'candidate': candidate,
        'cases': len(cases),
        'records': counter['records'],
        'failed_cases': len(failures),
        'elapsed_seconds': round(elapsed, 3),
        'failures': failures,
    }
    if args.out:
        common.write_report(args.out, report)
    print(f'prepared parity {"PASS" if not failures else "FAIL"}: {len(cases)} cases, '
          f'{counter["records"]} seed-runs, {len(failures)} failed, {elapsed:.2f}s')
    for failure in failures:
        print(f"  first failure: case={failure['case']} setup={failure['setup']} "
              f"path={failure.get('path')} seed={failure.get('seed')} {failure['detail']}")
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
