#!/usr/bin/env python
"""Compact-record parity through the real wasm pkg in Node.

Builds the app's globalsim-wasm wrapper against the candidate engine, runs
run_compact / run_compact_field / run_compact_gated for the corpus compact cases
and run_fork_compact for the fork cases in Node, and compares every returned
string with the frozen baseline strings.

The pkg build is cached under bench/parity/build/wasm/<label> until the wrapper
or the engine changes.

  python bench/parity/compare_compact_wasm.py --app-repo <path> --engine <engine dir>
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import wasm_pkg

NODE = 'node'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--app-repo', required=True)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--cases', default=os.path.join(common.CORPUS, 'cases.jsonl'))
    parser.add_argument('--setups', default=os.path.join(common.CORPUS, 'setups.jsonl'))
    parser.add_argument('--filter', default=None)
    parser.add_argument('--max-cases', type=int, default=0)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--pkg', default=None, help='use an already built pkg directory')
    parser.add_argument('--out', default=None)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()

    setups = common.load_setups(args.setups)
    cases = common.load_cases(args.cases, kind='compact')
    fork_cases = common.load_cases(args.cases, kind='fork')
    if args.filter:
        cases = [case for case in cases if args.filter in (case.get('tags') or [])]
    usable = []
    skipped = []
    for case in cases:
        setup = setups[case['setup']]
        if not setup.get('table'):
            # The wasm session has one skill table, and the wrapper has no
            # clear entry, so a request that relies on the bundled table cannot
            # share a Node session with the merged table. Native compact parity
            # covers those two cases.
            skipped.append(case['id'])
            continue
        usable.append(case)
    fork_usable = []
    fork_skipped = []
    for case in fork_cases:
        setup = setups[case['setup']]
        if not setup.get('table'):
            fork_skipped.append(case['id'])
            continue
        fork_usable.append(case)
    if args.max_cases:
        usable = usable[:args.max_cases]
    if not usable and not fork_usable:
        print('no usable compact cases', file=sys.stderr)
        return 2

    pkg = wasm_pkg.prebuilt(args.pkg) if args.pkg else wasm_pkg.build(args.app_repo, args.engine,
                                                                    label='candidate', force=args.rebuild)
    work = tempfile.mkdtemp(prefix='wasm-compact-')
    request_paths = {}
    jobs = []
    for case in usable:
        setup = setups[case['setup']]
        if case['setup'] not in request_paths:
            request = common.resolve_request(setup)
            path = os.path.join(work, case['setup'] + '.json')
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write(json.dumps(request, separators=(',', ':')))
            request_paths[case['setup']] = path
        request = common.resolve_request(setup)
        jobs.append({
            'kind': 'compact',
            'id': case['id'],
            'requestPath': request_paths[case['setup']],
            'table': setup['table'],
            'variant': case['variant'],
            'track': case.get('track') or '',
            'second': case.get('second', -1),
            'distance': case.get('distance', 0.0),
            'gate': case.get('gate', 0),
            'seeds': common.seed_list(case, request),
        })
    for case in fork_usable:
        setup = setups[case['setup']]
        if case['setup'] not in request_paths:
            request = common.resolve_request(setup)
            path = os.path.join(work, case['setup'] + '.json')
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write(json.dumps(request, separators=(',', ':')))
            request_paths[case['setup']] = path
        request = common.resolve_request(setup)
        jobs.append({
            'kind': 'fork',
            'id': case['id'],
            'requestPath': request_paths[case['setup']],
            'table': setup['table'],
            'gate': case.get('gate', -1),
            'variants': json.dumps(case['variants'], separators=(',', ':')),
            'track': case.get('track') or '',
            'second': case.get('second', -1),
            'distance': case.get('distance', 0.0),
            'seeds': common.seed_list(case, request),
        })
    config = {
        'pkgDir': pkg,
        'geometryDir': os.path.join(common.REPO, 'data', 'course_geometry'),
        'tableFiles': {name: path for name, path in common.TABLE_PATHS.items()},
        'jobs': jobs,
    }
    config_path = os.path.join(work, 'jobs.json')
    with open(config_path, 'w', encoding='utf-8') as handle:
        json.dump(config, handle)
    result = subprocess.run([NODE, os.path.join(common.HERE, 'node', 'wasm_compact.mjs'), config_path],
                            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600)
    if result.returncode != 0:
        print('node driver failed:\n' + result.stdout[-2000:] + '\n' + result.stderr[-3000:], file=sys.stderr)
        if args.out:
            common.write_report(args.out, {'stage': 'wasm-compact', 'cases': len(usable), 'records': 0,
                                           'failed_cases': 1,
                                           'failures': [{'detail': {'kind': 'node', 'error': result.stderr[-2000:]}}]})
        return 1

    def load_stored(name):
        path = os.path.join(common.ARTIFACTS, name)
        rows = {}
        if not os.path.exists(path):
            return rows
        with common.gzip.open(path, 'rt', encoding='utf-8') as handle:
            for line in handle:
                case_id, seed, text = line.rstrip('\n').split('\t', 2)
                rows[(case_id, seed)] = text
        return rows

    stored = load_stored('compact.jsonl.gz')
    stored_fork = load_stored('fork.jsonl.gz')
    fork_ids = {case['id'] for case in fork_usable}
    failures = []
    records = 0
    fork_records = 0
    for line in result.stdout.split('\n'):
        if not line:
            continue
        case_id, seed, text = line.split('\t', 2)
        records += 1
        is_fork = case_id in fork_ids
        if is_fork:
            fork_records += 1
        expected = (stored_fork if is_fork else stored).get((case_id, seed))
        if expected is None:
            failures.append({'case': case_id, 'seed': seed, 'detail': {'kind': 'missing-stored-baseline'}})
        elif expected != text:
            failures.append({'case': case_id, 'seed': seed,
                             'detail': common.diff_json_bytes(expected.encode(), text.encode())})
    report = {
        'stage': 'wasm-compact',
        'pkg': pkg,
        'cases': len(usable) + len(fork_usable),
        'compact_cases': len(usable),
        'fork_cases': len(fork_usable),
        'skipped_cases': skipped + fork_skipped,
        'records': records,
        'fork_records': fork_records,
        'failed_cases': len(failures),
        'failures': failures[:20],
    }
    if args.out:
        common.write_report(args.out, report)
    print(f'wasm compact parity {"PASS" if not failures else "FAIL"}: {len(usable)} compact and '
          f'{len(fork_usable)} fork cases, {records} records, {len(failures)} failed '
          f'(skipped {len(skipped) + len(fork_skipped)} bundled-table cases)')
    for failure in failures[:10]:
        print(f"  first failure: case={failure['case']} seed={failure['seed']} {failure['detail']}")
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())

