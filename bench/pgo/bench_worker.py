"""Interleaved ABBA timing of the plain and PGO engine workers.

Each round sends every bench case to plain, plain2, pgo, pgo, plain2 and plain.
plain2 is a second process of the same plain binary, so its spread against plain
is the same-binary noise floor. Times divide by the case's seed count.

    C:\\Python314\\python bench/pgo/bench_worker.py --plain plain.exe --pgo pgo.exe
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'bench', 'parity'))

import common  # noqa: E402


def worker_line(request, seeds, table):
    text = json.dumps({**request, 'seeds': seeds}, separators=(',', ':'), ensure_ascii=False)
    return '{"skillData":' + table + ',' + text[1:] + '\n'


def run_once(worker, line, count):
    started = time.perf_counter()
    worker.send(line)
    replies = [worker.reply(120) for _ in range(count)]
    elapsed = time.perf_counter() - started
    for reply in replies:
        if not reply or b'"error"' in reply[:64]:
            raise RuntimeError(f'worker returned {reply[:200]!r}')
    return elapsed


def median_ms(values, seeds):
    return statistics.median(values) / seeds * 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plain', required=True)
    parser.add_argument('--pgo', required=True)
    parser.add_argument('--cases', default=os.path.join(HERE, 'work', 'bench.json'))
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--out', default=os.path.join(HERE, 'work', 'bench-report.json'))
    args = parser.parse_args()
    cases = json.load(open(args.cases, encoding='utf-8'))['cases']
    table = open(common.TABLE_PATHS['merged'], encoding='utf-8').read().strip()
    workers = {
        'plain': common.Worker(common.find_executable(args.plain), 'json'),
        'plain2': common.Worker(common.find_executable(args.plain), 'json'),
        'pgo': common.Worker(common.find_executable(args.pgo), 'json'),
    }
    order = ['plain', 'plain2', 'pgo', 'pgo', 'plain2', 'plain']
    reports = []
    try:
        for case in cases:
            seeds = [int(seed) for seed in case['seeds']]
            line = worker_line(case['request'], seeds, table)
            for worker in workers.values():
                run_once(worker, line, len(seeds))
            times = {name: [] for name in workers}
            for _round in range(args.rounds):
                for name in order:
                    times[name].append(run_once(workers[name], line, len(seeds)))
            plain = median_ms(times['plain'], len(seeds))
            pgo = median_ms(times['pgo'], len(seeds))
            noise = median_ms(times['plain2'], len(seeds))
            reports.append({
                'case': case['name'],
                'split': case['split'],
                'fieldSize': case['fieldSize'],
                'plainMs': round(plain, 4),
                'pgoMs': round(pgo, 4),
                'noiseMs': round(noise, 4),
                'deltaPct': round((pgo - plain) / plain * 100.0, 2),
                'noisePct': round((noise - plain) / plain * 100.0, 2),
            })
    finally:
        for worker in workers.values():
            worker.close()

    def mean(values):
        return sum(values) / len(values)

    trained = [row for row in reports if row['split'] == 'training']
    heldout = [row for row in reports if row['split'] == 'holdout']
    summary = {
        'rounds': args.rounds,
        'trainedDeltaPct': round(mean([row['deltaPct'] for row in trained]), 2),
        'heldoutDeltaPct': round(mean([row['deltaPct'] for row in heldout]), 2),
        'trainedNoisePct': round(mean([row['noisePct'] for row in trained]), 2),
        'heldoutNoisePct': round(mean([row['noisePct'] for row in heldout]), 2),
        'allDeltaPct': round(mean([row['deltaPct'] for row in reports]), 2),
    }
    report = {'schema': 1, 'plain': args.plain, 'pgo': args.pgo,
              'cases': reports, 'summary': summary}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    print(f"{'case':<22}{'field':>6}{'plain ms':>10}{'pgo ms':>9}{'delta':>8}{'noise':>7}")
    for row in reports:
        print(f"{row['case']:<22}{row['fieldSize']:>6}{row['plainMs']:>10.3f}"
              f"{row['pgoMs']:>9.3f}{row['deltaPct']:>7.1f}%{row['noisePct']:>7.1f}%")
    print(f"summary: trained {summary['trainedDeltaPct']}% (noise {summary['trainedNoisePct']}%), "
          f"held-out {summary['heldoutDeltaPct']}% (noise {summary['heldoutNoisePct']}%), "
          f"all {summary['allDeltaPct']}%")
    print(f"report {args.out}")


if __name__ == '__main__':
    main()
