#!/usr/bin/env python
"""Generate the deterministic parity corpus for the CPU optimisation work.

Outputs, under bench/parity/corpus:
  setups.jsonl    named prepared requests (inline or referenced from examples/fixtures)
  cases.jsonl     worker, prepared-API and compact-record cases over those setups
  manifest.json   counts, coverage, hashes and the generator seed

Everything is derived from files in this repository plus the two app tables in
bench/parity/tables. Nothing depends on the clock or on the machine, so two runs
produce identical bytes.

Run: python bench/parity/gen_corpus.py [--out-dir <dir>]
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CORPUS = os.path.join(HERE, 'corpus')
TABLES = os.path.join(HERE, 'tables')

GENERATOR_SEED = 20261207

# Effect types race_solver_builder::valid_skill_type accepts. A skill with any
# other type fails preparation, so the pool excludes it.
SUPPORTED_TYPES = {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 21, 22, 27,
                   28, 29, 31, 32, 35, 36, 37, 38, 42}

STRATEGIES = ['Nige', 'Senkou', 'Sasi', 'Oikomi', 'Oonige']
APTITUDES = list('SABCDEFG')
GROUNDS = ['Good', 'Yielding', 'Soft', 'Heavy']
WEATHERS = ['Sunny', 'Cloudy', 'Rainy', 'Snowy']
SEASONS = ['Spring', 'Summer', 'Autumn', 'Winter', 'Sakura']
TIMES = ['midday', 'morning', 'evening', 'night', 'none']
GRADES = ['g1', 'g2', 'g3', 'op', 'preop', 'maiden', 'debut', 'daily']

# Field sizes, smallest to 18. The first pass uses each of these once.
FIELD_SIZES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18,
               9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 18, 12, 9, 9]

# App-realistic preset field names, used by the benchmark as well.
MOB_PRESET = 'default'


def read_json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with open(path, 'rb') as handle:
        return sha256_bytes(handle.read())


def app_table(name):
    return read_json(os.path.join(TABLES, name))


def condition_names():
    src = open(os.path.join(REPO, 'src', 'activation_conditions.rs'), encoding='utf-8').read()
    return set(re.findall(r'c\.insert\(\s*"([a-z0-9_]+)"', src))


IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def condition_ok(expr, known):
    if not expr:
        return True
    return all(name in known for name in IDENT.findall(expr))


def effects(skill):
    for alt in skill.get('alternatives') or []:
        for effect in alt.get('effects') or []:
            yield effect


def effect_pairs(skill):
    return {(effect.get('type'), effect.get('target')) for effect in effects(skill)}


def is_demerit_effect(kind, value):
    # Mirrors race_field::is_skill_demerit.
    if kind in (13, 14):
        return True
    if kind == 10:
        return value > 1.0
    if kind == 29:
        return not (value < 0.0)
    if kind in (1, 2, 3, 4, 5, 8, 9, 21, 22, 27, 28, 30, 31, 32):
        return value < 0.0
    return False


def is_debuff_skill(skill):
    for effect in effects(skill):
        if effect.get('target') != 1 and is_demerit_effect(effect.get('type'), effect.get('modifier', 0) / 10000.0):
            return True
    return False


def is_targeted_positive(skill):
    for effect in effects(skill):
        if effect.get('target') != 1 and not is_demerit_effect(effect.get('type'), effect.get('modifier', 0) / 10000.0):
            return True
    return False


def types_of(skill):
    return {effect.get('type') for effect in effects(skill)}


def reads_skill_count(skill):
    # A ghost or a dropped skill that reads this count refuses the seed at fork time.
    for alt in skill.get('alternatives') or []:
        for key in ('condition', 'precondition'):
            if 'same_skill_horse_count' in (alt.get(key) or ''):
                return True
    return False


def strip_random_skills(pool, runner):
    # A field with a random-activation pool refuses every fork, so fork setups drop them.
    kept = []
    for entry in runner['skills']:
        sid = entry if isinstance(entry, str) else entry.get('skillId')
        if types_of(pool.table[str(sid)]) & {36, 37, 38}:
            continue
        kept.append(entry)
    runner['skills'] = kept


def skill_object(entry):
    if isinstance(entry, str):
        return {'skillId': entry, 'level': 1}
    return {'skillId': str(entry['skillId']), 'level': int(entry.get('level', 1)),
            'isUnique': bool(entry.get('isUnique', False))}


class SkillPool:
    def __init__(self, table):
        self.table = table
        known = condition_names()
        self.ids = []
        for sid in sorted(table):
            skill = table[sid]
            alternatives = skill.get('alternatives') or []
            if not alternatives:
                continue
            if any(effect.get('type') not in SUPPORTED_TYPES for effect in effects(skill)):
                continue
            if any(not condition_ok(alt.get('condition'), known) or not condition_ok(alt.get('precondition'), known)
                   for alt in alternatives):
                continue
            self.ids.append(sid)
        self.unique = [s for s in self.ids if table[s].get('rarity') in (5, 6)]
        self.evolved = [s for s in self.ids if table[s].get('rarity') == 6]
        self.debuff = [s for s in self.ids if is_debuff_skill(table[s])]
        self.targeted = [s for s in self.ids if is_targeted_positive(table[s])]
        self.heal = [s for s in self.ids if 9 in types_of(table[s])]
        self.lane = [s for s in self.ids if types_of(table[s]) & {11, 12, 35}]
        self.random = [s for s in self.ids if types_of(table[s]) & {36, 37}]
        self.kakari = [s for s in self.ids if types_of(table[s]) & {13, 14, 29}]
        self.current = [s for s in self.ids if types_of(table[s]) & {21, 22}]
        self.rack = self._cover_rack()
        # Skills a fork can add without hitting a seed refusal: no stat flip and
        # no random-activation reservation.
        self.fork_safe = [s for s in self.ids if not (types_of(table[s]) & {6, 36, 37, 38})]
        self.pairs = set().union(*(effect_pairs(table[s]) for s in self.ids)) if self.ids else set()

    def _cover_rack(self):
        pairs = {s: effect_pairs(self.table[s]) for s in self.ids}
        uncovered = set().union(*pairs.values()) if pairs else set()
        rack = []
        remaining = list(self.ids)
        while uncovered:
            best = max(remaining, key=lambda s: len(pairs[s] & uncovered))
            gained = pairs[best] & uncovered
            if not gained:
                break
            rack.append(best)
            uncovered -= gained
        return rack

    def pick(self, rng, n, categories=(), avoid=()):
        out = []
        for _ in range(n):
            bucket = None
            for _attempt in range(40):
                name = rng.choice(categories) if categories else None
                if name is None:
                    bucket = self.ids
                else:
                    bucket = getattr(self, name)
                if not bucket:
                    continue
                candidate = rng.choice(bucket)
                if candidate not in out and candidate not in avoid:
                    out.append(candidate)
                    break
        return out

    def rack_slice(self, index, count):
        out = []
        start = (index * 3) % len(self.rack)
        for step in range(len(self.rack)):
            sid = self.rack[(start + step) % len(self.rack)]
            if sid not in out:
                out.append(sid)
            if len(out) == count:
                break
        return out


def skill_entry(pool, sid, use_object, unique_level=None):
    if not use_object:
        return sid
    level = 1
    is_unique = False
    if unique_level is not None and sid in pool.unique:
        level = unique_level
        is_unique = True
    return {'skillId': sid, 'level': level, 'isUnique': is_unique}


def make_runner(pool, rng, index, skill_count, use_objects, style=None, with_team=False,
                with_career=False):
    strategy = style or rng.choice(STRATEGIES)
    stats = {
        'speed': rng.choice([rng.randrange(900, 1501), rng.randrange(1100, 1801), 2000, 1201]),
        'stamina': rng.choice([rng.randrange(500, 1301), rng.randrange(800, 1601), 2000]),
        'power': rng.choice([rng.randrange(500, 1401), rng.randrange(800, 1601), 1200]),
        'guts': rng.choice([rng.randrange(300, 1201), rng.randrange(600, 1501), 1999]),
        'wisdom': rng.choice([rng.randrange(300, 1501), rng.randrange(600, 1601), 2000]),
    }
    runner = {
        **stats,
        'strategy': strategy,
        'distanceAptitude': rng.choice(APTITUDES),
        'surfaceAptitude': rng.choice(APTITUDES),
        'strategyAptitude': rng.choice(APTITUDES),
        'mood': rng.randrange(-2, 3),
        'gateIndex': index,
        'skills': [],
    }
    chosen = []
    if rng.random() < 0.7:
        chosen += pool.pick(rng, 1, categories=['unique'])
    chosen += pool.rack_slice(index, min(4, skill_count))
    if skill_count > 4:
        chosen += pool.pick(rng, min(2, skill_count - 4), categories=['heal', 'lane', 'kakari', 'current', 'targeted'])
    if rng.random() < 0.5:
        chosen += pool.pick(rng, 1, categories=['debuff'])
    if rng.random() < 0.15:
        chosen += pool.pick(rng, 1, categories=['random'])
    chosen = list(dict.fromkeys(chosen))[:skill_count]
    unique_level = rng.randrange(1, 7) if rng.random() < 0.5 else 1
    runner['skills'] = [skill_entry(pool, sid, use_objects, unique_level) for sid in chosen]
    if with_team:
        runner['teamId'] = index % 2
    if with_career:
        runner['fans'] = rng.choice([0, 19999, 50000, 99999, 160000, 999999])
        runner['careerWins'] = rng.choice([0, 5, 6, 14, 18, 25, 40])
        runner['teamRank'] = rng.choice([0, 1, 5, 6, 10, 11, 15, 16, 20, 21, 50])
        runner['popularity'] = rng.randrange(0, 4)
    return runner


PROFILE_KEYS = ['laneSelectionVersion', 'raceInitializationVersion', 'positionKeepVersion',
                'skillValueVersion', 'raceContextVersion']


def profile_from_example():
    line = open(os.path.join(REPO, 'examples', 'v77-race.jsonl'), encoding='utf-8').readline()
    request = json.loads(line)
    flags = ['experimentalRetailInitialization', 'experimentalRetailSections',
             'experimentalRetailRuntime', 'experimentalRetailGeometry']
    profile = {key: request[key] for key in PROFILE_KEYS if key in request}
    for key in flags:
        profile[key] = bool(request.get(key, False))
    profile['retainAllFrames'] = True
    profile['dataSignature'] = request.get('dataSignature', '')
    return profile


class Corpus:
    def __init__(self):
        self.courses = read_json(os.path.join(REPO, 'data', 'course_data.json'))
        self.pool = SkillPool(app_table('skills-merged.json'))
        self.mobs = app_table('mob-presets.json')
        self.profile = profile_from_example()
        self.setups = []
        self.cases = []
        self.notes = {}
        self.rng = random.Random(GENERATOR_SEED)

    def course_ids(self):
        # A course without a captured geometry asset cannot prepare a retail
        # race, so it cannot be part of the corpus.
        geometry = os.path.join(REPO, 'data', 'course_geometry')
        return sorted(cid for cid in self.courses
                      if os.path.exists(os.path.join(geometry, cid + '.json')))

    def course_plan(self):
        """One course per (distance, surface), so every distance appears once."""
        by_key = {}
        for cid in self.course_ids():
            course = self.courses[cid]
            by_key.setdefault((course['distance'], course['surface']), []).append(cid)
        plan = []
        for key in sorted(by_key):
            ids = by_key[key]
            plan.append(ids[(key[0] // 100) % len(ids)])
        # Long and short ends, plus dirt, are all in `plan` already. Reuse in a
        # fixed rotation for setups past the end.
        return plan

    def add_setup(self, setup_id, request, table, distance, tags):
        assert not any(s['id'] == setup_id for s in self.setups), setup_id
        assert table in (None, 'merged', 'v70')
        if table:
            for key in ('skillData',):
                assert key not in request, 'table setups must not carry skillData'
        self.setups.append({'id': setup_id, 'request': request, 'table': table,
                            'distance': distance, 'tags': tags})

    def add_referenced_setup(self, setup_id, tags, request_file=None, request_line=None, fixture=None):
        assert not any(s['id'] == setup_id for s in self.setups), setup_id
        setup = {'id': setup_id, 'table': None, 'distance': 0, 'tags': tags}
        if request_file is not None:
            setup['request_file'] = request_file
            setup['request_line'] = request_line
            lines = open(os.path.join(REPO, request_file), encoding='utf-8').read().strip().split('\n')
            request = json.loads(lines[request_line - 1])
        else:
            setup['fixture'] = fixture
            with gzip.open(os.path.join(REPO, 'tests', 'fixtures', fixture), 'rt', encoding='utf-8') as handle:
                request = json.load(handle)['input']
        if request.get('courseId') in self.courses:
            setup['distance'] = self.courses[str(request['courseId'])]['distance']
        self.setups.append(setup)

    def add_case(self, setup_id, kind, **kwargs):
        case = {'id': f'{kind}-{len(self.cases):05d}', 'setup': setup_id, 'kind': kind}
        case.update(kwargs)
        self.cases.append(case)
        return case

    # --- worker cases -----------------------------------------------------

    def worker(self, setup, seeds=None, mode='json', omit=False, retain=None,
               threads=None, replay=False, tags=()):
        self.add_case(setup, 'worker', mode=mode,
                      seeds=seeds, threads=threads, omit_frames=omit,
                      retain_all_frames=retain, replay_worker=replay,
                      tags=list(tags))

    def prepared(self, setup, path, mode, seeds, retain=True):
        self.add_case(setup, 'prepared', mode=mode, path=path, seeds=seeds,
                      retain_all_frames=retain)

    def fork(self, setup, seeds, gate=-1, track='', second=-1, distance=None, variants=None):
        if distance is None:
            distance = self.setup_distance(setup)
        self.add_case(setup, 'fork', gate=gate, seeds=seeds, track=track, second=second,
                      distance=distance, variants=variants or [])

    def compact(self, setup, seeds, variant='compact', track='', second=-1,
                distance=None, gate=0):
        if distance is None:
            distance = self.setup_distance(setup)
        self.add_case(setup, 'compact', variant=variant, seeds=seeds, track=track,
                      second=second, distance=distance, gate=gate)

    def pick_ghosts(self, request, owned, count):
        # A skill several other runners own is likely to fire for the player too,
        # so the ghost reaches a mid-race tick instead of copying the incumbent.
        owned_by = {}
        for index, horse in enumerate(request['horses']):
            if index == request['playerHorseIndex']:
                continue
            for entry in horse['skills']:
                sid = entry if isinstance(entry, str) else str(entry['skillId'])
                owned_by[sid] = owned_by.get(sid, 0) + 1
        pool = [sid for sid in sorted(owned_by, key=lambda sid: (-owned_by[sid], sid))
                if sid not in owned and sid in self.pool.table
                and not (types_of(self.pool.table[sid]) & {6, 36, 37, 38})
                and not reads_skill_count(self.pool.table[sid])]
        return pool[:count]

    def ghost_setup(self, index, course, field_size, count, explicit_order=False):
        setup_id = self.build_retail(index, course, field_size, tags=['ghost'], paired=True,
                                     skill_count=6, no_random=True)
        request = next(s for s in self.setups if s['id'] == setup_id)['request']
        player = request['horses'][request['playerHorseIndex']]
        owned = [entry if isinstance(entry, str) else str(entry['skillId'])
                 for entry in player['skills']]
        entries = []
        for place, sid in enumerate(self.pick_ghosts(request, owned, count)):
            entry = {'skillId': sid, 'level': 1}
            if explicit_order and place == 0:
                entry['order'] = 0
            entries.append(entry)
        request['ghostSkills'] = entries
        return setup_id

    def fork_variants(self, setup_id):
        request = next(s for s in self.setups if s['id'] == setup_id)['request']
        player = request['horses'][request['playerHorseIndex']]
        owned = [skill_object(entry) for entry in player['skills']]
        ghosts = [entry['skillId'] for entry in request['ghostSkills']]
        # A unique never fires, so a drop of one would only copy the incumbent.
        droppable = [entry for entry in owned if not entry.get('isUnique')] or owned
        keep = [entry for entry in owned if entry is not droppable[-1]]
        plans = [
            ('add-ghost', owned + [skill_object(ghosts[0])]),
            ('drop-owned', list(keep)),
            ('swap', list(keep) + [skill_object(ghosts[0])]),
            ('unchanged', list(owned)),
        ]
        return [{'id': name, 'skills': skills} for name, skills in plans if skills]

    def setup_distance(self, setup_id):
        for setup in self.setups:
            if setup['id'] == setup_id:
                return setup['distance']
        raise KeyError(setup_id)

    def seeds(self, count, boundary=True):
        out = []
        if boundary:
            out += [0, 1, -1, 2147483647, -2147483648, 123456789, -987654321,
                    100003, 107922, 115841]
        while len(out) < count:
            out.append(self.rng.randrange(-2 ** 31, 2 ** 31))
        return out[:count]

    # --- builders ---------------------------------------------------------

    def build_retail(self, index, course, field_size, tags=(), style='plain',
                     skill_count=None, paired=False, teams=False, career=False,
                     no_random=False):
        rng = self.rng
        course_row = self.courses[str(course)]
        use_objects = index % 3 != 0
        count = skill_count or (6 + index % 7)
        horses = []
        for i in range(field_size):
            runner = make_runner(self.pool, rng, i, count, use_objects,
                                 style=STRATEGIES[i % 5] if style == 'styles' else None,
                                 with_team=teams, with_career=career)
            if no_random:
                strip_random_skills(self.pool, runner)
            horses.append(runner)
        request = dict(self.profile)
        request['seed'] = self.seeds(1)[0]
        request['courseId'] = int(course)
        request['groundCondition'] = GROUNDS[index % len(GROUNDS)]
        request['weather'] = WEATHERS[(index // len(GROUNDS)) % len(WEATHERS)]
        request['season'] = SEASONS[(index // (len(GROUNDS) * len(WEATHERS))) % len(SEASONS)]
        request['time'] = TIMES[index % len(TIMES)]
        request['grade'] = GRADES[index % len(GRADES)]
        request['playerHorseIndex'] = index % field_size if index % 5 else 0
        if paired:
            request['pairedRandomStreams'] = True
        if style == 'conserve':
            request['traceConservePower'] = True
        if style == 'startup':
            request['experimentalRetailStartup'] = True
        if style == 'nowisdom':
            request['wisdomChecks'] = False
        if style == 'single':
            request['singleMode'] = True
        request['horses'] = horses
        setup_id = f'retail-{index:02d}'
        self.add_setup(setup_id, request, 'merged', course_row['distance'],
                       list(tags) + ['retail'])
        return setup_id

    def build_default(self, index, course, field_size, table, tags=()):
        rng = self.rng
        use_objects = index % 2 == 0
        horses = [make_runner(self.pool, rng, i, 4 + index % 6, use_objects,
                              with_career=index % 4 == 0) for i in range(field_size)]
        request = {key: self.profile[key] for key in PROFILE_KEYS}
        request['seed'] = self.seeds(1)[0]
        request['courseId'] = int(course)
        request['groundCondition'] = GROUNDS[(index + 1) % len(GROUNDS)]
        request['weather'] = WEATHERS[(index + 2) % len(WEATHERS)]
        request['season'] = SEASONS[(index + 3) % len(SEASONS)]
        request['time'] = TIMES[(index + 1) % len(TIMES)]
        request['grade'] = GRADES[(index + 3) % len(GRADES)]
        request['playerHorseIndex'] = index % field_size
        if index % 5 == 0:
            request['experimentalLaterStaminaMechanics'] = True
        if index % 6 == 1:
            request['wisdomChecks'] = False
        if index % 7 == 2:
            request['singleMode'] = True
        request['horses'] = horses
        setup_id = f'default-{index:02d}'
        self.add_setup(setup_id, request, table, self.courses[str(course)]['distance'],
                       list(tags) + ['default'])
        return setup_id

    def build_mob_preset(self, index, course, tags=()):
        rng = self.rng
        preset = self.mobs[MOB_PRESET]['runners']
        horses = []
        for i, runner in enumerate(preset):
            horses.append({
                **{key: runner[key] for key in ('speed', 'stamina', 'power', 'guts', 'wisdom',
                                                'strategy', 'distanceAptitude', 'surfaceAptitude',
                                                'strategyAptitude', 'mood')},
                'gateIndex': i,
                'skills': list(runner['skills']),
            })
        horses.insert(0, make_runner(self.pool, rng, 0, 12, True, style='Senkou'))
        for position, horse in enumerate(horses):
            horse['gateIndex'] = position
        request = dict(self.profile)
        request['seed'] = self.seeds(1)[0]
        request['courseId'] = int(course)
        request['groundCondition'] = 'Good'
        request['weather'] = 'Sunny'
        request['season'] = 'Spring'
        request['time'] = 'midday'
        request['grade'] = 'g1'
        request['playerHorseIndex'] = 0
        if index % 2 == 0:
            request['pairedRandomStreams'] = True
        request['horses'] = horses
        setup_id = f'mob-{index:02d}'
        self.add_setup(setup_id, request, 'merged', self.courses[str(course)]['distance'],
                       list(tags) + ['retail', 'mobs'])
        return setup_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default=CORPUS)
    args = parser.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    corpus = Corpus()
    plan = corpus.course_plan()
    rng = corpus.rng

    # --- retail setups -----------------------------------------------------
    retail = []
    for index in range(30):
        course = plan[index % len(plan)]
        size = FIELD_SIZES[index % len(FIELD_SIZES)]
        style = 'plain'
        paired = index % 3 == 1
        teams = index in (7, 22)
        career = index % 4 == 2
        if index == 12:
            style = 'conserve'
        elif index == 17:
            style = 'startup'
        elif index == 20:
            style = 'nowisdom'
        elif index == 25:
            style = 'single'
        elif index == 27:
            style = 'styles'
        count = 14 if size >= 16 else (10 if size >= 10 else 6)
        retail.append(corpus.build_retail(index, course, size, style=style,
                                          skill_count=count, paired=paired,
                                          teams=teams, career=career))

    mobs = [corpus.build_mob_preset(i, c) for i, c in enumerate(['10504', '10506'])]

    # --- default (non-retail) setups --------------------------------------
    default = []
    default_courses = ['10201', '10106', '10101', '10310', '10405', '10609',
                       '10303', '10610', '10102', '10304', '10611', '10107',
                       '10103', '10311']
    for index, course in enumerate(default_courses):
        table = 'v70' if index % 2 == 0 else None
        default.append(corpus.build_default(index, course, FIELD_SIZES[(index + 4) % len(FIELD_SIZES)],
                                            table))

    # --- referenced setups: examples and test fixtures --------------------
    example_files = sorted(f for f in os.listdir(os.path.join(REPO, 'examples')) if f.endswith('.jsonl'))
    examples = []
    for name in example_files:
        setup_id = 'example-' + name[:-len('.jsonl')]
        corpus.add_referenced_setup(setup_id, ['example'], request_file=os.path.join('examples', name),
                                    request_line=1)
        examples.append(setup_id)

    fixture_dir = os.path.join(REPO, 'tests', 'fixtures')
    fixture_names = []
    fixture_setups = []
    for root in ('accuracy', 'unresolved'):
        folder = os.path.join(fixture_dir, root)
        for name in sorted(os.listdir(folder)):
            if not name.endswith('.json.gz'):
                continue
            rel = os.path.join(root, name)
            fixture_names.append(rel)
            setup_id = 'fixture-' + name[:-len('.json.gz')]
            fixture_setups.append(setup_id)
            corpus.add_referenced_setup(setup_id, ['fixture', root], fixture=rel)
    # --- worker cases ------------------------------------------------------
    for index, setup_id in enumerate(retail):
        seeds20 = corpus.seeds(20)
        corpus.worker(setup_id, seeds20, tags=['full'])
        corpus.worker(setup_id, seeds20, omit=True, tags=['results'])
        if index % 4 == 0:
            corpus.worker(setup_id, corpus.seeds(12), retain=False, tags=['sparse'])
        if index % 6 == 1:
            corpus.worker(setup_id, None, tags=['single'])
        if index % 8 == 3:
            corpus.worker(setup_id, corpus.seeds(8), threads=4, tags=['threads'])
        if index % 9 == 4:
            corpus.worker(setup_id, corpus.seeds(8), threads=0, tags=['threads-all'])
        if index % 7 == 5:
            corpus.worker(setup_id, corpus.seeds(8), replay=True, tags=['replay-worker'])
    for setup_id in mobs:
        corpus.worker(setup_id, corpus.seeds(12), tags=['full', 'mobs'])
        corpus.worker(setup_id, corpus.seeds(12), omit=True, tags=['results', 'mobs'])

    # Binary worker output is a process-level setting, so the mode rides on
    # each case and the comparer starts a separate worker per mode.
    for index, setup_id in enumerate(retail):
        if index % 5 == 4:
            continue
        corpus.worker(setup_id, corpus.seeds(12), mode='binary', tags=['binary', 'full'])
        corpus.worker(setup_id, corpus.seeds(16), mode='binary', omit=True, tags=['binary', 'results'])
        if index % 5 == 0:
            corpus.worker(setup_id, corpus.seeds(12), mode='binary', retain=False, tags=['binary', 'sparse'])
        if index % 9 == 2:
            corpus.worker(setup_id, corpus.seeds(8), mode='binary', threads=4, tags=['binary', 'threads'])
    for setup_id in mobs:
        corpus.worker(setup_id, corpus.seeds(10), mode='binary', tags=['binary', 'full', 'mobs'])

    for index, setup_id in enumerate(default):
        corpus.worker(setup_id, corpus.seeds(12), tags=['full'])
        corpus.worker(setup_id, corpus.seeds(16), omit=True, tags=['results'])
        if index % 3 == 0:
            corpus.worker(setup_id, corpus.seeds(10), retain=False, tags=['sparse'])
        if index % 2 == 0:
            corpus.worker(setup_id, corpus.seeds(10), mode='binary', tags=['binary', 'full'])
            corpus.worker(setup_id, corpus.seeds(12), mode='binary', omit=True, tags=['binary', 'results'])
        if index % 5 == 1:
            corpus.worker(setup_id, None, tags=['single'])

    # Example and fixture requests keep their own seed in the single-request
    # case; the binary case adds seeds of its own.
    for setup_id in examples:
        corpus.worker(setup_id, None, tags=['example', 'full'])
        corpus.worker(setup_id, corpus.seeds(2), mode='binary', tags=['example', 'binary'])
    for setup_id in fixture_setups:
        corpus.worker(setup_id, None, tags=['fixture'])
        corpus.worker(setup_id, None, mode='binary', tags=['fixture', 'binary'])
    # Request-shaped fixture used by the unit tests for stateful preconditions.
    corpus.add_referenced_setup('fixture-stateful-precondition', ['fixture', 'unit'],
                                request_file=os.path.join('tests', 'fixtures', 'stateful_precondition_reuse.json'),
                                request_line=1)
    corpus.worker('fixture-stateful-precondition', corpus.seeds(1), tags=['fixture', 'unit'])
    corpus.worker('fixture-stateful-precondition', corpus.seeds(1), mode='binary', tags=['fixture', 'unit'])

    # Recoverable errors: one reply per seed, no process loss.
    corpus.add_case(retail[0], 'worker', mode='json', seeds=[2147483647, 2 ** 40], threads=None,
                    omit_frames=False, retain_all_frames=True, replay_worker=False, tags=['error'])
    corpus.add_case(retail[1], 'worker', mode='json', seeds=None, threads=None, omit_frames=False,
                    retain_all_frames=True, replay_worker=False, tags=['error'], malformed='not json')
    corpus.add_case(retail[2], 'worker', mode='json', seeds=[0], threads=None, omit_frames=False,
                    retain_all_frames=True, replay_worker=False, tags=['error'], drop_field='horses')

    # --- prepared-API cases ----------------------------------------------
    for index, setup_id in enumerate(retail[::2]):  # 15 setups
        corpus.prepared(setup_id, 'run', 'binary', corpus.seeds(6))
        corpus.prepared(setup_id, 'run_reduced', 'binary', corpus.seeds(6))
        if index % 3 == 0:
            corpus.prepared(setup_id, 'run', 'json', corpus.seeds(4))
            corpus.prepared(setup_id, 'run_reduced', 'json', corpus.seeds(4))
    for index, setup_id in enumerate(default[::2]):
        corpus.prepared(setup_id, 'run', 'binary', corpus.seeds(4))
        corpus.prepared(setup_id, 'run_reduced', 'binary', corpus.seeds(4))
        if index % 2 == 0:
            corpus.prepared(setup_id, 'run', 'json', corpus.seeds(3))
            corpus.prepared(setup_id, 'run_reduced', 'json', corpus.seeds(3))
    for index, setup_id in enumerate(examples):
        if index % 3 == 0:
            corpus.prepared(setup_id, 'run', 'binary', corpus.seeds(3, boundary=False))
            corpus.prepared(setup_id, 'run_reduced', 'binary', corpus.seeds(3, boundary=False))

    # --- compact-record cases --------------------------------------------
    for index, setup_id in enumerate(retail):
        track = ''
        if index % 2 == 0:
            track = first_player_skill(corpus, setup_id)
        distance = corpus.setup_distance(setup_id)
        if index % 4 == 0:
            distance = 0
        corpus.compact(setup_id, corpus.seeds(12), track=track, distance=distance)
        if index % 5 == 1:
            second = 1 if index % 10 == 1 else 8
            corpus.compact(setup_id, corpus.seeds(8), variant='compact', second=second,
                           track=track, distance=distance)
        if index % 6 == 2:
            corpus.compact(setup_id, corpus.seeds(8), variant='field', track=track, distance=distance)
    for setup_id in mobs:
        corpus.compact(setup_id, corpus.seeds(10), track=first_player_skill(corpus, setup_id))
        corpus.compact(setup_id, corpus.seeds(6), variant='field')
    for index, setup_id in enumerate(retail[1:4]):
        corpus.compact(setup_id, corpus.seeds(6), variant='gated', gate=index)
    for setup_id in default[:2]:
        corpus.compact(setup_id, corpus.seeds(8), distance=0)

    # --- ghost-skill and fork cases (last, so the draws above stay put) ---
    ghost_setups = []
    for index, course in enumerate([plan[3], plan[11], plan[19]]):
        ghost_setups.append(corpus.ghost_setup(30 + index, course, [5, 9, 12][index],
                                               2 + index % 2, explicit_order=index == 1))
    for index, setup_id in enumerate(ghost_setups):
        corpus.worker(setup_id, corpus.seeds(8), tags=['ghost', 'full'])
        corpus.worker(setup_id, corpus.seeds(8), mode='binary', tags=['ghost', 'binary'])
        corpus.worker(setup_id, corpus.seeds(6), omit=True, tags=['ghost', 'results'])
        corpus.prepared(setup_id, 'run', 'binary', corpus.seeds(4))
        corpus.prepared(setup_id, 'run_reduced', 'binary', corpus.seeds(4))
        corpus.compact(setup_id, corpus.seeds(8), track=first_player_skill(corpus, setup_id))
        corpus.compact(setup_id, corpus.seeds(6), variant='field')
        corpus.fork(setup_id, corpus.seeds(4), variants=corpus.fork_variants(setup_id))
        if index == 0:
            corpus.fork(setup_id, corpus.seeds(3), gate=2,
                        variants=corpus.fork_variants(setup_id))

    # --- write ------------------------------------------------------------
    setup_lines = [json.dumps(s, sort_keys=True, separators=(',', ':')) for s in corpus.setups]
    case_lines = [json.dumps(c, sort_keys=True, separators=(',', ':')) for c in corpus.cases]
    setup_blob = ('\n'.join(setup_lines) + '\n').encode()
    case_blob = ('\n'.join(case_lines) + '\n').encode()
    write_or_check(os.path.join(out_dir, 'setups.jsonl'), setup_blob)
    write_or_check(os.path.join(out_dir, 'cases.jsonl'), case_blob)

    counts = {'setups': len(corpus.setups), 'cases': len(corpus.cases)}
    for kind in ('worker', 'prepared', 'compact', 'fork'):
        kind_cases = [c for c in corpus.cases if c['kind'] == kind]
        counts[kind + '_cases'] = len(kind_cases)
        counts[kind + '_seed_races'] = sum(len(c.get('seeds') or [None]) for c in kind_cases)
    kinds = {}
    for case in corpus.cases:
        if case['kind'] == 'worker':
            key = case['mode'] + ('-omit' if case.get('omit_frames') else '') + \
                  ('-sparse' if case.get('retain_all_frames') is False else '')
        elif case['kind'] == 'prepared':
            key = case['path'] + '-' + case['mode']
        elif case['kind'] == 'fork':
            key = 'fork-gated' if case.get('gate', -1) >= 0 else 'fork'
        else:
            key = 'compact-' + case['variant']
        kinds[key] = kinds.get(key, 0) + len(case.get('seeds') or [None])

    covered = set()
    types_covered = set()
    targets_covered = set()
    for setup in corpus.setups:
        request = setup.get('request')
        if request is None:
            continue
        for horse in request.get('horses', []):
            for entry in horse.get('skills', []):
                sid = entry if isinstance(entry, str) else entry.get('skillId')
                skill = corpus.pool.table.get(str(sid))
                if skill:
                    covered.add(str(sid))
                    for pair in effect_pairs(skill):
                        types_covered.add(pair[0])
                        targets_covered.add(pair[1])
    manifest = {
        'generator_seed': GENERATOR_SEED,
        'counts': counts,
        'seed_races_by_mode': kinds,
        'skills_used': len(covered),
        'skill_pool': len(corpus.pool.ids),
        'effect_types_used': sorted(t for t in types_covered if t is not None),
        'effect_targets_used': sorted(t for t in targets_covered if t is not None),
        'rack': corpus.pool.rack,
        'files': {
            'setups.jsonl': {'sha256': sha256_bytes(setup_blob), 'bytes': len(setup_blob)},
            'cases.jsonl': {'sha256': sha256_bytes(case_blob), 'bytes': len(case_blob)},
            'tables/skills-merged.json': {'sha256': sha256_file(os.path.join(TABLES, 'skills-merged.json'))},
            'tables/mob-presets.json': {'sha256': sha256_file(os.path.join(TABLES, 'mob-presets.json'))},
            'data/v70-skill-data.json': {'sha256': sha256_file(os.path.join(REPO, 'data', 'v70-skill-data.json'))},
        },
        'examples': examples,
        'fixtures': len(fixture_names),
        'ghost_setups': ghost_setups,
    }
    manifest_blob = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    write_or_check(os.path.join(out_dir, 'manifest.json'), manifest_blob)

    print(json.dumps({k: counts[k] for k in ('setups', 'cases', 'worker_seed_races',
                                            'prepared_seed_races', 'compact_seed_races',
                                            'fork_seed_races')}))
    print('skills used', len(covered), 'of pool', len(corpus.pool.ids),
          'effect types', len(types_covered), 'targets', len(targets_covered))
    print('modes', json.dumps(kinds, sort_keys=True))


def first_player_skill(corpus, setup_id):
    for setup in corpus.setups:
        if setup['id'] != setup_id:
            continue
        request = setup['request']
        player = request['horses'][request['playerHorseIndex']]
        for entry in player['skills']:
            sid = entry if isinstance(entry, str) else entry.get('skillId')
            if sid:
                return str(sid)
        return ''
    return ''


def write_or_check(path, blob):
    if os.path.exists(path):
        with open(path, 'rb') as handle:
            if handle.read() == blob:
                return
    with open(path, 'wb') as handle:
        handle.write(blob)


if __name__ == '__main__':
    main()

