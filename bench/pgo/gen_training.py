"""Generate the mixed race corpus that trains the profile-guided engine builds.

The corpus covers what the app's sim server runs: retail-v77 fields of 9 runners
on every course distance from 1000 m to 3600 m and both surfaces, 12- and
18-runner fields, the app mob presets, and race conditions from the app's CM
preset table. Two splits are written:

  work/training.jsonl  the PGO training input, 3 seeds per setup
  work/holdout.jsonl   setups and seeds the training never sees, for benchmarks

The merged skill table is embedded in every line because the worker has no
per-session table. That makes the file tens of MB, so it is generated under the
ignored bench/pgo/work/ directory, not committed. The generator is deterministic
and takes a few seconds.

Run:
    C:\\Python314\\python bench/pgo/gen_training.py
Then:
    C:\\Python314\\python tools/build_pgo.py --inputs bench/pgo/work/training.jsonl ...
"""
import argparse
import copy
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'bench', 'parity'))

import common  # noqa: E402
import gen_corpus  # noqa: E402

TRAIN_SEED_BASE = 1500000000
HOLDOUT_SEED_BASE = 1600000000
BENCH_SEED_BASE = 1650000000
TABLE = common.TABLE_PATHS['merged']

# Conditions of six entries in the app's cm-presets.generated.json, as
# (courseId, ground, weather, season). Time is midday and grade g1 in the app.
CM_PRESETS = [
    ('10606', 'Good', 'Sunny', 'Spring'),      # Taurus Cup, 2025-08-17
    ('10604', 'Soft', 'Rainy', 'Autumn'),      # Scorpio Cup, 2025-12-28
    ('10504', 'Good', 'Sunny', 'Spring'),      # Aries Cup, 2026-04-20
    ('11103', 'Yielding', 'Sunny', 'Autumn'),  # Virgo Cup, 2026-08-05
    ('10808', 'Good', 'Sunny', 'Autumn'),      # Scorpio Cup, 2026-09-15
    ('10811', 'Good', 'Sunny', 'Spring'),      # Aries Cup, 2026-12-27
]

HOLDOUT_CM = [
    ('10602', 'Yielding', 'Sunny', 'Summer'),
    ('10906', 'Yielding', 'Sunny', 'Summer'),
    ('10903', 'Good', 'Cloudy', 'Autumn'),
]

CONDITIONS = [
    ('Good', 'Sunny', 'Spring'),
    ('Yielding', 'Cloudy', 'Summer'),
    ('Soft', 'Rainy', 'Autumn'),
    ('Heavy', 'Snowy', 'Winter'),
    ('Good', 'Rainy', 'Sakura'),
]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def setup_request(corpus, setup_id):
    for setup in corpus.setups:
        if setup['id'] == setup_id:
            return setup
    raise KeyError(setup_id)


def set_conditions(request, ground, weather, season, time='midday', grade='g1'):
    request['groundCondition'] = ground
    request['weather'] = weather
    request['season'] = season
    request['time'] = time
    request['grade'] = grade


def mob_setup(corpus, preset_key, course, conditions, index):
    """One app mob preset field plus the player runner, as in the app's 9-runner field."""
    preset = corpus.mobs[preset_key]['runners']
    horses = [{key: runner[key] for key in ('speed', 'stamina', 'power', 'guts', 'wisdom',
                                            'strategy', 'distanceAptitude', 'surfaceAptitude',
                                            'strategyAptitude', 'mood')} for runner in preset]
    for gate, horse in enumerate(horses):
        horse['gateIndex'] = gate
        horse['skills'] = list(preset[gate]['skills'])
    player = gen_corpus.make_runner(corpus.pool, corpus.rng, 0, 12, True, style='Senkou')
    horses.insert(0, player)
    for gate, horse in enumerate(horses):
        horse['gateIndex'] = gate
    request = dict(corpus.profile)
    request['seed'] = 0
    request['courseId'] = int(course)
    set_conditions(request, *conditions)
    request['playerHorseIndex'] = 0
    request['pairedRandomStreams'] = True
    request['horses'] = horses
    setup_id = f'mob-{preset_key}-{index:02d}'
    corpus.add_setup(setup_id, request, 'merged',
                     corpus.courses[str(course)]['distance'], ['retail', 'mobs'])
    return setup_id


def build_train(corpus):
    plan = corpus.course_plan()
    setups = []
    for index, course in enumerate(plan):
        setups.append(corpus.build_retail(index, course, 9, paired=index % 3 == 1))
    extra = [
        ('10602', 12, 10, ('Yielding', 'Cloudy', 'Winter')),
        ('11101', 12, 10, ('Heavy', 'Snowy', 'Winter')),
        ('10905', 18, 14, ('Good', 'Sunny', 'Sakura')),
        ('10510', 18, 14, ('Soft', 'Rainy', 'Autumn')),
    ]
    index = len(plan)
    for course, size, skills, conditions in extra:
        setups.append(corpus.build_retail(index, course, size, skill_count=skills,
                                          paired=index % 3 == 1))
        set_conditions(setup_request(corpus, setups[-1])['request'], *conditions)
        index += 1
    setups.append(mob_setup(corpus, 'default', '10504',
                            ('Good', 'Sunny', 'Spring'), index))
    index += 1
    setups.append(mob_setup(corpus, 'default', '10506',
                            ('Good', 'Sunny', 'Spring'), index))
    index += 1
    setups.append(mob_setup(corpus, 'bare', '10504',
                            ('Good', 'Sunny', 'Spring'), index))
    index += 1
    for course, ground, weather, season in CM_PRESETS:
        setups.append(corpus.build_retail(index, course, 9, paired=True))
        request = setup_request(corpus, setups[-1])['request']
        set_conditions(request, ground, weather, season)
        index += 1
    return setups


def build_holdout(corpus, train):
    used = {str(setup_request(corpus, setup_id)['request']['courseId']) for setup_id in train}
    candidates = [course for course in corpus.course_ids() if course not in used]
    # A spread over distances and both surfaces, not a prefix of the sorted ids.
    picks = [candidates[i] for i in range(0, len(candidates), max(1, len(candidates) // 10))][:10]
    setups = []
    for offset, course in enumerate(picks):
        index = 100 + offset
        size = 9
        if offset == 3:
            size = 12
        elif offset == 7:
            size = 18
        skills = 14 if size >= 16 else (10 if size >= 12 else 7)
        setups.append(corpus.build_retail(index, course, size, skill_count=skills,
                                          paired=offset % 2 == 0))
        request = setup_request(corpus, setups[-1])['request']
        set_conditions(request, *CONDITIONS[offset % len(CONDITIONS)])
    for offset, (course, ground, weather, season) in enumerate(HOLDOUT_CM):
        index = 200 + offset
        setups.append(corpus.build_retail(index, course, 9, paired=True))
        request = setup_request(corpus, setups[-1])['request']
        set_conditions(request, ground, weather, season)
    return setups


def seed(index, split):
    base = TRAIN_SEED_BASE if split == 'training' else HOLDOUT_SEED_BASE
    return base + index * 997


def lines(corpus, setup_ids, split, per_setup, table_text):
    out = []
    coverage = {'distances': set(), 'surfaces': set(), 'field_sizes': set(),
                'grounds': set(), 'weathers': set(), 'seasons': set(), 'paired': 0}
    for index, setup_id in enumerate(setup_ids):
        setup = setup_request(corpus, setup_id)
        distance = setup['distance']
        course = corpus.courses[str(setup['request']['courseId'])]
        coverage['distances'].add(distance)
        coverage['surfaces'].add(course['surface'])
        coverage['field_sizes'].add(len(setup['request']['horses']))
        coverage['grounds'].add(setup['request']['groundCondition'])
        coverage['weathers'].add(setup['request']['weather'])
        coverage['seasons'].add(setup['request']['season'])
        if setup['request'].get('pairedRandomStreams'):
            coverage['paired'] += 1
        for k in range(per_setup):
            request = copy.deepcopy(setup['request'])
            request['seed'] = seed(index, split) + k
            text = json.dumps(request, separators=(',', ':'), ensure_ascii=False)
            out.append('{"skillData":' + table_text + ',' + text[1:])
    return out, coverage


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(row)
            handle.write('\n')


def input_hashes(corpus, setup_ids):
    geometry = os.path.join(REPO, 'data', 'course_geometry')
    courses = sorted({str(setup_request(corpus, s)['request']['courseId']) for s in setup_ids})
    geo = hashlib.sha256()
    for course in courses:
        path = os.path.join(geometry, course + '.json')
        geo.update(course.encode())
        geo.update(bytes.fromhex(sha256_file(path)))
    return {
        'examples/v77-race.jsonl': sha256_file(os.path.join(REPO, 'examples', 'v77-race.jsonl')),
        'bench/parity/tables/mob-presets.json': sha256_file(
            os.path.join(REPO, 'bench', 'parity', 'tables', 'mob-presets.json')),
        'bench/parity/tables/skills-merged.json': sha256_file(TABLE),
        'data/course_data.json': sha256_file(os.path.join(REPO, 'data', 'course_data.json')),
        'course_geometry': {'courses': courses, 'sha256': geo.hexdigest()},
    }


def write_bench(out_dir, corpus, train, holdout):
    """One small mixed case per workload shape, plus the request text."""
    cm_courses = {str(entry['courseId']) for entry in _cm_entries()}

    def first(setup_ids, label, size=None, course=None, cm=None, min_distance=None):
        for setup_id in setup_ids:
            setup = setup_request(corpus, setup_id)
            request = setup['request']
            if size is not None and len(request['horses']) != size:
                continue
            if course is not None and str(request['courseId']) != str(course):
                continue
            if min_distance is not None and setup['distance'] < min_distance:
                continue
            if cm is not None and (str(request['courseId']) in cm_courses) != cm:
                continue
            return setup
        raise RuntimeError(f'no setup for bench case {label}')

    specs = [
        ('train-mob-9', 'training', train, {'size': 9, 'course': '10504'}),
        ('train-cm-10604', 'training', train, {'size': 9, 'course': '10604'}),
        ('train-field-18', 'training', train, {'size': 18}),
        ('train-field-12-dirt', 'training', train, {'size': 12, 'course': '11101'}),
        ('holdout-mob-9', 'holdout', holdout, {'size': 9, 'cm': False, 'min_distance': 1600}),
        ('holdout-cm', 'holdout', holdout, {'size': 9, 'cm': True}),
        ('holdout-field-18', 'holdout', holdout, {'size': 18}),
        ('holdout-field-12', 'holdout', holdout, {'size': 12}),
    ]
    cases = []
    for index, (name, split, setup_ids, query) in enumerate(specs):
        setup = first(setup_ids, name, **query)
        request = copy.deepcopy(setup['request'])
        request.pop('seed', None)
        cases.append({
            'name': name,
            'split': split,
            'courseId': request['courseId'],
            'distance': setup['distance'],
            'fieldSize': len(request['horses']),
            'seeds': [BENCH_SEED_BASE + index * 100 + k for k in range(5)],
            'request': request,
        })
    path = os.path.join(out_dir, 'bench.json')
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump({'schema': 1, 'cases': cases}, handle, indent=2)
        handle.write('\n')
    return {'path': path, 'bytes': os.path.getsize(path), 'sha256': sha256_file(path),
            'cases': len(cases)}


def _cm_entries():
    """CM condition courses used by either split, mirrored from the app table."""
    return [{'courseId': int(course)} for course, _, _, _ in CM_PRESETS + HOLDOUT_CM]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default=os.path.join(HERE, 'work'))
    parser.add_argument('--seeds', type=int, default=3,
                        help='seeds per setup in the training split')
    parser.add_argument('--holdout-seeds', type=int, default=2,
                        help='seeds per setup in the holdout split')
    args = parser.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    table_text = open(TABLE, encoding='utf-8').read().strip()

    corpus = gen_corpus.Corpus()
    train = build_train(corpus)
    holdout = build_holdout(corpus, train)
    train_lines, train_cover = lines(corpus, train, 'training', args.seeds, table_text)
    holdout_lines, holdout_cover = lines(corpus, holdout, 'holdout', args.holdout_seeds,
                                         table_text)

    def write_split(name, rows, setups, cover):
        path = os.path.join(out_dir, name + '.jsonl')
        write_jsonl(path, rows)
        return {
            'path': path,
            'bytes': os.path.getsize(path),
            'sha256': sha256_file(path),
            'requests': len(rows),
            'setups': len(setups),
            'coverage': {key: sorted(value) if isinstance(value, set) else value
                         for key, value in cover.items()},
        }

    report = {
        'generator': 'bench/pgo/gen_training.py',
        'generator_seed': gen_corpus.GENERATOR_SEED,
        'table': TABLE,
        'training': write_split('training', train_lines, train, train_cover),
        'holdout': write_split('holdout', holdout_lines, holdout, holdout_cover),
        'bench': write_bench(out_dir, corpus, train, holdout),
        'inputs': input_hashes(corpus, train + holdout),
        'seed_bases': {'training': TRAIN_SEED_BASE, 'holdout': HOLDOUT_SEED_BASE,
                       'bench': BENCH_SEED_BASE},
    }
    with open(os.path.join(out_dir, 'manifest.json'), 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write('\n')
    for split in ('training', 'holdout'):
        item = report[split]
        print(f"{split}: {item['requests']} requests, {item['setups']} setups, "
              f"{item['bytes']} bytes, sha256 {item['sha256']}")
    print(f"manifest: {os.path.join(out_dir, 'manifest.json')}")


if __name__ == '__main__':
    main()
