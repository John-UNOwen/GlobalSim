#!/usr/bin/env python
"""Generate the deterministic soak corpus for rare-branch parity.

The regular corpus runs a few seeds per setup. This generator builds app-like
mob fields at several distances, retail-v77 fields and non-retail fields, then
spreads roughly 22,500 seed-races over them, so race events that depend on the
seed (rushing, blocking, healers, late-race conditions) are exercised many
times.

Outputs, under --out-dir (default bench/parity/build/soak):
  setups.jsonl    the soak requests
  cases.jsonl     worker, prepared-API and compact cases over them
  manifest.json   counts per kind and the generator seed

Fixed seed, so two runs produce identical bytes. The files live under build/,
which is not committed.

Run: python bench/parity/gen_soak.py [--out-dir <dir>]
"""

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_corpus as gc

SOAK_SEED = 20261208
BUILD = os.path.join(HERE, 'build', 'soak')

# One mob field per distance so late-race and start branches see many race
# lengths. 1000 m to 3600 m is the whole range of captured courses.
MOB_DISTANCES = [1000, 1400, 1600, 2000, 2400, 2600, 3000, 3600]
# Retail-v77 fields: distance and runner count, covering small and large fields.
RETAIL_PLAN = [(1200, 9), (1800, 12), (2000, 16), (2200, 14), (2500, 18), (3200, 10)]
# Non-retail path: distance, runner count and skill table.
DEFAULT_PLAN = [(1150, 9, 'merged'), (1500, 12, None), (1900, 6, 'v70'),
                (3600, 16, 'merged')]

BULK_SEEDS = 500


def pick_course(corpus, distance, offset=0):
    ids = [cid for cid in corpus.course_ids()
           if corpus.courses[cid]['distance'] == distance]
    if not ids:
        raise KeyError(f'no course with geometry at {distance} m')
    return ids[offset % len(ids)]


def build(corpus):
    mobs = []
    for index, distance in enumerate(MOB_DISTANCES):
        setup_id = corpus.build_mob_preset(index, pick_course(corpus, distance, index), tags=['soak'])
        request = next(s for s in corpus.setups if s['id'] == setup_id)['request']
        request['playerHorseIndex'] = [0, 4, 8, 2][index % 4]
        request['pairedRandomStreams'] = index % 2 == 0
        request['groundCondition'] = gc.GROUNDS[index % len(gc.GROUNDS)]
        request['weather'] = gc.WEATHERS[(index // 2) % len(gc.WEATHERS)]
        request['season'] = gc.SEASONS[index % len(gc.SEASONS)]
        request['time'] = gc.TIMES[index % len(gc.TIMES)]
        request['grade'] = gc.GRADES[index % len(gc.GRADES)]
        if index == 3:
            request['wisdomChecks'] = False
        if index == 5:
            request['traceConservePower'] = True
        if index == 6:
            request['experimentalRetailStartup'] = True
        if index == 7:
            request['singleMode'] = True
        mobs.append(setup_id)

    styles = {0: 'conserve', 2: 'startup', 4: 'nowisdom'}
    retail = []
    for index, (distance, size) in enumerate(RETAIL_PLAN):
        setup_id = corpus.build_retail(100 + index, pick_course(corpus, distance, index), size,
                                       style=styles.get(index, 'plain'),
                                       skill_count=14 if size >= 16 else (10 if size >= 10 else 6),
                                       paired=index % 2 == 1, teams=index == 3,
                                       career=index % 4 == 2, tags=['soak'])
        retail.append(setup_id)

    default = []
    for index, (distance, size, table) in enumerate(DEFAULT_PLAN):
        default.append(corpus.build_default(100 + index, pick_course(corpus, distance, index),
                                            size, table, tags=['soak']))

    all_setups = mobs + retail + default
    # Bulk results-only worker runs: 18 fields x 1,000 seed-races.
    for setup_id in all_setups:
        for _ in range(2):
            corpus.worker(setup_id, corpus.seeds(BULK_SEEDS), omit=True, tags=['soak', 'bulk'])
    # Frame-carrying and transport variants.
    for index, setup_id in enumerate(mobs):
        corpus.worker(setup_id, corpus.seeds(12), tags=['soak', 'full'])
        if index % 2 == 0:
            corpus.worker(setup_id, corpus.seeds(20), retain=False, tags=['soak', 'sparse'])
    for index, setup_id in enumerate(retail):
        corpus.worker(setup_id, corpus.seeds(6), tags=['soak', 'full'])
        if index % 2 == 0:
            corpus.worker(setup_id, corpus.seeds(12), retain=False, tags=['soak', 'sparse'])
    for setup_id in default:
        corpus.worker(setup_id, corpus.seeds(10), tags=['soak', 'full'])
    corpus.worker(mobs[0], corpus.seeds(30), mode='binary', omit=True, tags=['soak', 'binary'])
    corpus.worker(retail[0], corpus.seeds(20), mode='binary', omit=True, tags=['soak', 'binary'])
    corpus.worker(mobs[1], corpus.seeds(20), threads=4, tags=['soak', 'threads'])
    corpus.worker(retail[1], corpus.seeds(12), threads=4, tags=['soak', 'threads'])

    # Prepared packets: every float64 frame value, reduced and full frames.
    for setup_id in all_setups:
        for _ in range(2):
            corpus.prepared(setup_id, 'run_reduced', 'binary', corpus.seeds(25))
    for setup_id in mobs[:2] + retail[:2]:
        corpus.prepared(setup_id, 'run', 'binary', corpus.seeds(20))
    for setup_id in mobs[:2]:
        corpus.prepared(setup_id, 'run_reduced', 'json', corpus.seeds(10))

    # Compact records: the app's hot path.
    for index, setup_id in enumerate(mobs):
        track = gc.first_player_skill(corpus, setup_id) if index % 2 == 0 else ''
        corpus.compact(setup_id, corpus.seeds(150), track=track)
        corpus.compact(setup_id, corpus.seeds(50), variant='field', track=track)
    for index, setup_id in enumerate(retail):
        corpus.compact(setup_id, corpus.seeds(150))
        if index % 2 == 0:
            corpus.compact(setup_id, corpus.seeds(50), variant='gated', gate=index)
    for setup_id in default:
        corpus.compact(setup_id, corpus.seeds(150))
    for index, setup_id in enumerate(mobs[:2]):
        corpus.compact(setup_id, corpus.seeds(50), second=1 if index else 8)

    return {'mobs': mobs, 'retail': retail, 'default': default}


def counts(setups, cases):
    out = {'setups': len(setups), 'cases': len(cases)}
    for kind in ('worker', 'prepared', 'compact'):
        kind_cases = [c for c in cases if c['kind'] == kind]
        out[kind + '_cases'] = len(kind_cases)
        out[kind + '_seed_races'] = sum(len(c.get('seeds') or [None]) for c in kind_cases)
    out['seed_races'] = out['worker_seed_races'] + out['prepared_seed_races'] + \
        out['compact_seed_races']
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default=BUILD)
    args = parser.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    corpus = gc.Corpus()
    corpus.rng = random.Random(SOAK_SEED)
    groups = build(corpus)

    setup_lines = [json.dumps(s, sort_keys=True, separators=(',', ':')) for s in corpus.setups]
    case_lines = [json.dumps(c, sort_keys=True, separators=(',', ':')) for c in corpus.cases]
    with open(os.path.join(out_dir, 'setups.jsonl'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(setup_lines) + '\n')
    with open(os.path.join(out_dir, 'cases.jsonl'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(case_lines) + '\n')
    summary = counts(corpus.setups, corpus.cases)
    manifest = {'generator_seed': SOAK_SEED, 'counts': summary, 'groups': groups}
    with open(os.path.join(out_dir, 'manifest.json'), 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print(json.dumps(summary, sort_keys=True))
    print(f'wrote {len(corpus.setups)} setups and {len(corpus.cases)} cases to {out_dir}')


if __name__ == '__main__':
    main()
