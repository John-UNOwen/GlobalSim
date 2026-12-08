#!/usr/bin/env python
"""Compact-record parity: the exact strings the app wrapper's `run_compact`
and `run_compact_field` return, from the frozen baseline and from the candidate.

The baseline strings are frozen once into artifacts/baseline/compact.jsonl.gz
(`--freeze`, built from the unmodified wrapper source at the pinned app commit
plus the frozen baseline engine). Later runs compare the candidate against those
stored strings, so a rewritten wrapper or engine is measured against the
original bytes, not against a rebuild of the baseline.

  python bench/parity/compare_compact.py --baseline <compact_ref> --freeze --jobs 8
  python bench/parity/compare_compact.py --candidate <compact_ref> [--verify-baseline <compact_ref>]
  python bench/parity/compare_compact.py --baseline <compact_ref> --candidate <compact_ref> --live

Records are `case<TAB>seed<TAB>compact JSON` lines in the gzip file.
`--live` compares the two reference drivers directly instead of the stored
strings, for case sets that have no frozen records (the soak corpus).
"""

import argparse
import gzip
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

STORED = os.path.join(common.ARTIFACTS, 'compact.jsonl.gz')
BASELINE_INFO = os.path.join(common.ARTIFACTS, 'baseline.json')


def run_compact(exe, request_path, case, table_path, geometry_dir, seeds, timeout):
    cmd = [exe, '--request', request_path, '--variant', case['variant'],
           '--track', case.get('track') or '', '--second', str(case.get('second', -1)),
           '--distance', repr(case.get('distance', 0.0)), '--geometry-dir', geometry_dir]
    if case['variant'] == 'gated':
        cmd += ['--gate', str(case.get('gate', 0))]
    if table_path:
        cmd += ['--table', table_path]
    stdin = '\n'.join(str(seed) for seed in seeds) + '\n'
    result = subprocess.run(cmd, input=stdin.encode(), capture_output=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f'compact_ref exited {result.returncode}: {result.stderr.decode("utf-8", "replace")[-800:]}')
    lines = result.stdout.decode('utf-8').split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    if len(lines) != len(seeds):
        raise RuntimeError(f'compact_ref returned {len(lines)} records for {len(seeds)} seeds')
    return lines


def record_key(case_id, seed):
    return case_id, str(seed)


def load_stored(path=STORED):
    records = {}
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            line = line.rstrip('\n')
            if not line:
                continue
            case_id, seed, text = line.split('\t', 2)
            records[(case_id, seed)] = text
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', default=None)
    parser.add_argument('--candidate', default=None)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--verify-baseline', action='store_true')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--cases', default=os.path.join(common.CORPUS, 'cases.jsonl'))
    parser.add_argument('--setups', default=os.path.join(common.CORPUS, 'setups.jsonl'))
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--filter', default=None)
    parser.add_argument('--limit-fail', type=int, default=10)
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--out', default=None)
    parser.add_argument('--baseline-commit', default=None)
    parser.add_argument('--app-commit', default=None)
    parser.add_argument('--wrapper-sha', default=None)
    parser.add_argument('--worker-sha', default=None)
    args = parser.parse_args()

    setups = common.load_setups(args.setups)
    cases = common.load_cases(args.cases, kind='compact')
    if args.filter:
        cases = [case for case in cases if args.filter in (case.get('tags') or [])]
    if not cases:
        print('no compact cases', file=sys.stderr)
        return 2

    geometry_dir = os.path.join(common.REPO, 'data', 'course_geometry')
    work = tempfile.mkdtemp(prefix='compact-parity-')
    request_paths = {}
    request_lock = threading.Lock()
    failures = []
    failure_lock = threading.Lock()
    counter = {'records': 0}

    def request_path_for(setup_id):
        with request_lock:
            if setup_id not in request_paths:
                request = common.resolve_request(setups[setup_id])
                path = os.path.join(work, setup_id + '.json')
                with open(path, 'w', encoding='utf-8') as handle:
                    handle.write(common.json.dumps(request, separators=(',', ':')))
                request_paths[setup_id] = path
            return request_paths[setup_id]

    def execute(exe, case, path, table):
        seeds = common.seed_list(case, common.resolve_request(setups[case['setup']]))
        records = run_compact(exe, path, case, table, geometry_dir, seeds, args.timeout)
        return seeds, records

    if args.freeze:
        if not args.baseline:
            parser.error('--freeze needs --baseline')
        baseline = common.find_executable(args.baseline)
        os.makedirs(common.ARTIFACTS, exist_ok=True)
        print(f'freezing compact baseline: {len(cases)} cases from {baseline}', flush=True)
        collected = []

        def freeze_case(case):
            setup = setups[case['setup']]
            path = request_path_for(case['setup'])
            table = common.TABLE_PATHS[setup['table']] if setup.get('table') else None
            seeds, records = execute(baseline, case, path, table)
            with failure_lock:
                for seed, text in zip(seeds, records):
                    collected.append((case['id'], str(seed), text))
                counter['records'] += len(records)
                if counter['records'] % 100 < len(records):
                    print(f'  frozen {counter["records"]} records', flush=True)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(freeze_case, cases))

        order = {case['id']: index for index, case in enumerate(cases)}
        collected.sort(key=lambda item: (order[item[0]], int(item[1])))
        blob = gzip.compress(''.join(f'{a}\t{b}\t{c}\n' for a, b, c in collected).encode('utf-8'), mtime=0)
        with open(STORED, 'wb') as handle:
            handle.write(blob)
        info = {
            'kind': 'compact-record baseline',
            'engine_sha256': args.worker_sha,
            'baseline_commit': args.baseline_commit,
            'app_commit': args.app_commit,
            'wrapper_sha256': args.wrapper_sha,
            'compact_ref_sha256': common.sha256(open(baseline, 'rb').read()),
            'stored_sha256': common.sha256(blob),
            'cases': len(cases),
            'records': len(collected),
            'files': {'compact.jsonl.gz': {'sha256': common.sha256(blob), 'bytes': len(blob)}},
        }
        existing = {}
        if os.path.exists(BASELINE_INFO):
            with open(BASELINE_INFO, encoding='utf-8') as handle:
                existing = common.json.load(handle)
        existing.update(info)
        common.write_report(BASELINE_INFO, existing)
        print(f'frozen {len(collected)} compact records to {STORED} '
              f'({len(blob)} bytes, sha256 {info["stored_sha256"][:12]})')
        return 0

    if not args.candidate:
        parser.error('a comparison needs --candidate')

    if args.live:
        if not args.baseline:
            parser.error('--live needs --baseline')
        baseline = common.find_executable(args.baseline)
        candidate = common.find_executable(args.candidate)
        started = common.now()
        print(f'compact live parity: {len(cases)} cases, baseline={baseline}, '
              f'candidate={candidate}', flush=True)

        def compare_live(case):
            setup = setups[case['setup']]
            path = request_path_for(case['setup'])
            table = common.TABLE_PATHS[setup['table']] if setup.get('table') else None
            seeds, left = execute(baseline, case, path, table)
            _, right = execute(candidate, case, path, table)
            out = []
            for index, (expected, actual) in enumerate(zip(left, right)):
                if expected != actual:
                    out.append({'case': case['id'], 'setup': case['setup'],
                                'seed': seeds[index],
                                'detail': common.diff_json_bytes(expected.encode(),
                                                                 actual.encode())})
                    break
            if len(left) != len(right):
                out.append({'case': case['id'], 'setup': case['setup'],
                            'detail': {'kind': 'record-count', 'baseline': len(left),
                                       'candidate': len(right)}})
            with failure_lock:
                counter['records'] += len(right)
            return out

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for case_results in pool.map(compare_live, cases):
                failures.extend(case_results)
        elapsed = common.now() - started
        failures = failures[:args.limit_fail]
        report = {
            'stage': 'compact-live',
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
        status = 'PASS' if not failures else 'FAIL'
        print(f'compact live parity {status}: {len(cases)} cases, {counter["records"]} records, '
              f'{len(failures)} failed, {elapsed:.2f}s')
        for failure in failures[:args.limit_fail]:
            print(f"  first failure: case={failure['case']} setup={failure.get('setup')} "
                  f"seed={failure.get('seed')} {failure['detail']}")
        return 0 if not failures else 1

    candidate = common.find_executable(args.candidate)
    stored = load_stored()
    counters = {'records': 0}
    started = common.now()
    mode_label = 'candidate vs stored baseline'
    print(f'compact parity: {len(cases)} cases, {len(stored)} stored records, {mode_label}', flush=True)

    def compare_case(case):
        setup = setups[case['setup']]
        path = request_path_for(case['setup'])
        table = common.TABLE_PATHS[setup['table']] if setup.get('table') else None
        case_failures = []
        try:
            seeds, records = execute(candidate, case, path, table)
        except Exception as exc:
            return [{'case': case['id'], 'setup': case['setup'], 'detail': {'kind': 'candidate-run', 'error': str(exc)}}]
        for seed, text in zip(seeds, records):
            expected = stored.get(record_key(case['id'], seed))
            if expected is None:
                case_failures.append({'case': case['id'], 'setup': case['setup'], 'seed': seed,
                                      'detail': {'kind': 'missing-stored-baseline'}})
                continue
            if expected != text:
                detail = common.diff_json_bytes(expected.encode(), text.encode())
                case_failures.append({'case': case['id'], 'setup': case['setup'], 'variant': case['variant'],
                                      'seed': seed, 'detail': detail})
        with failure_lock:
            counters['records'] += len(records)
        return case_failures

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(compare_case, cases))
    for case_results in results:
        if case_results:
            failures.extend(case_results)

    verify_failures = []
    if args.verify_baseline:
        if not args.baseline:
            parser.error('--verify-baseline needs --baseline')
        baseline = common.find_executable(args.baseline)
        print('verifying the frozen baseline still reproduces its stored records', flush=True)

        def verify_case(case):
            setup = setups[case['setup']]
            path = request_path_for(case['setup'])
            table = common.TABLE_PATHS[setup['table']] if setup.get('table') else None
            seeds, records = execute(baseline, case, path, table)
            out = []
            for seed, text in zip(seeds, records):
                expected = stored.get(record_key(case['id'], seed))
                if expected != text:
                    out.append({'case': case['id'], 'seed': seed,
                                'detail': {'kind': 'baseline-drift',
                                           'diff': common.diff_json_bytes(expected.encode(), text.encode())}})
            return out

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for verify_results in pool.map(verify_case, cases):
                verify_failures.extend(verify_results)

    elapsed = common.now() - started
    failures = failures[:args.limit_fail] + verify_failures[:args.limit_fail]
    report = {
        'stage': 'compact',
        'candidate': candidate,
        'stored_records': len(stored),
        'cases': len(cases),
        'records': counters['records'],
        'failed_cases': len(failures),
        'baseline_drift': len(verify_failures),
        'elapsed_seconds': round(elapsed, 3),
        'failures': failures,
    }
    if args.out:
        common.write_report(args.out, report)
    status = 'PASS' if not failures else 'FAIL'
    print(f'compact parity {status}: {len(cases)} cases, {counters["records"]} records, '
          f'{len(failures)} failed, {elapsed:.2f}s')
    for failure in failures[:args.limit_fail]:
        print(f"  first failure: case={failure['case']} setup={failure.get('setup')} "
              f"seed={failure.get('seed')} {failure['detail']}")
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
