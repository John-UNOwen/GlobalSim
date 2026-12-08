#!/usr/bin/env python
"""Worker parity: run baseline and candidate workers over the corpus and compare
every reply byte for byte.

Each shard keeps one baseline worker and one candidate worker alive for its
slice of the corpus, so repeated setups also exercise the worker's setup cache.
A shard restarts its pair after a mismatch or a dead worker.

Run: python bench/parity/compare_worker.py --baseline <exe> --candidate <exe>
        [--jobs 8] [--filter TAG] [--limit-fail 10] [--out report.json]
"""

import argparse
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


class Shard:
    def __init__(self, name, cases, setups, baseline, candidate, timeout):
        self.name = name
        self.cases = cases
        self.setups = setups
        self.baseline_exe = baseline
        self.candidate_exe = candidate
        self.timeout = timeout
        self.workers = None
        self.requests = {}

    def start(self):
        mode = self.cases[0]['mode'] if self.cases else 'json'
        replay = bool(self.cases[0].get('replay_worker')) if self.cases else False
        self.workers = (common.Worker(self.baseline_exe, mode, replay),
                        common.Worker(self.candidate_exe, mode, replay))

    def stop(self):
        if not self.workers:
            return
        for worker in self.workers:
            try:
                worker.close()
            except Exception:
                pass
        self.workers = None

    def request_for(self, setup_id):
        if setup_id not in self.requests:
            setup = self.setups[setup_id]
            self.requests[setup_id] = (common.resolve_request(setup), common.table_text(setup))
        return self.requests[setup_id]

    def run(self, progress, limit_fail):
        failures = []
        checked_seeds = 0
        started = common.now()
        self.start()
        try:
            for index, case in enumerate(self.cases):
                setup = self.setups[case['setup']]
                request, table = self.request_for(case['setup'])
                line = common.worker_line(case, setup, request, table)
                seeds = common.seed_list(case, request)
                expected = len(seeds)
                mode = case['mode']
                try:
                    for worker in self.workers:
                        worker.send(line)
                    for reply_index in range(expected):
                        left = self.workers[0].reply(self.timeout)
                        right = self.workers[1].reply(self.timeout)
                        checked_seeds += 1
                        if left != right:
                            detail = common.diff_reply(left, right, mode)
                            failures.append({
                                'case': case['id'], 'setup': case['setup'], 'mode': mode,
                                'seed_index': reply_index, 'seed': seeds[reply_index],
                                'detail': detail,
                            })
                            raise Mismatch()
                except Mismatch:
                    self.stop()
                    self.start()
                except (EOFError, queue.Empty, BrokenPipeError, OSError) as exc:
                    failures.append({
                        'case': case['id'], 'setup': case['setup'], 'mode': mode,
                        'seed_index': None, 'seed': None,
                        'detail': {'kind': 'engine-transport', 'error': repr(exc),
                                   'baseline_stderr': common.stderr_tail(self.workers[0]),
                                   'candidate_stderr': common.stderr_tail(self.workers[1])},
                    })
                    self.stop()
                    self.start()
                with progress['lock']:
                    progress['cases'] += 1
                    progress['seeds'] += expected
                    progress['failed'] += len(failures)
                    if progress['cases'] % 25 == 0:
                        elapsed = common.now() - progress['start']
                        print(f"  worker: {progress['cases']}/{progress['total']} cases, "
                              f"{progress['seeds']} replies, {progress['failed']} failed, "
                              f"{elapsed:.1f}s", flush=True)
                if len(failures) >= limit_fail:
                    break
        finally:
            self.stop()
        return failures, checked_seeds, common.now() - started


class Mismatch(Exception):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--cases', default=os.path.join(common.CORPUS, 'cases.jsonl'))
    parser.add_argument('--setups', default=os.path.join(common.CORPUS, 'setups.jsonl'))
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--filter', default=None)
    parser.add_argument('--limit-fail', type=int, default=10)
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    baseline = common.find_executable(args.baseline)
    candidate = common.find_executable(args.candidate)
    setups = common.load_setups(args.setups)
    cases = common.load_cases(args.cases, kind='worker')
    if args.filter:
        cases = [case for case in cases if args.filter in (case.get('tags') or [])]
    if not cases:
        print('no worker cases', file=sys.stderr)
        return 2

    buckets = {}
    for case in cases:
        key = (case['mode'], bool(case.get('replay_worker')))
        buckets.setdefault(key, []).append(case)

    shards = []
    total = len(cases)
    for key, bucket in sorted(buckets.items()):
        share = max(1, round(args.jobs * len(bucket) / total))
        for slot in range(share):
            slice_ = bucket[slot::share]
            if slice_:
                shards.append(Shard(f'{key[0]}-{slot}', slice_, setups, baseline, candidate, args.timeout))

    progress = {'lock': threading.Lock(), 'cases': 0, 'seeds': 0, 'failed': 0, 'total': total,
                'failures': [], 'start': common.now()}
    print(f'worker parity: {total} cases, {len(shards)} shards, baseline={baseline}, candidate={candidate}',
          flush=True)

    results = []
    started = common.now()
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        futures = [pool.submit(shard.run, progress, args.limit_fail) for shard in shards]
        for future in futures:
            results.append(future.result())

    elapsed = common.now() - started
    failures = []
    for shard_failures, _seeds, _shard_time in results:
        failures.extend(shard_failures)
    failures = failures[:args.limit_fail]
    replies = sum(seed_count for _f, seed_count, _t in results)
    report = {
        'stage': 'worker',
        'baseline': baseline,
        'candidate': candidate,
        'cases': total,
        'replies': replies,
        'failed_cases': len(failures),
        'elapsed_seconds': round(elapsed, 3),
        'failures': failures,
    }
    if args.out:
        common.write_report(args.out, report)
    print(f'worker parity {"PASS" if not failures else "FAIL"}: {total} cases, {replies} replies, '
          f'{len(failures)} failed, {elapsed:.2f}s')
    for failure in failures:
        print(f"  first failure: case={failure['case']} setup={failure['setup']} "
              f"seed_index={failure['seed_index']} seed={failure['seed']} {failure['detail']}")
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
