"""Verify Slice-87 GloVe query results and emit per-query, trial and paired CSVs.

Requires only Python >=3.10 and oracle.jsonl, not the input vectors or an SDK.
Usage: python verify_glove.py --root RUN_DIRECTORY --glove GLOVE_DIRECTORY
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import statistics
from itertools import product
from pathlib import Path

N = 1_183_514
K = 10
TOLERANCE = 3e-5
ARMS = ('single', 'auto')
ROUNDS = (1, 2, 3)
PHASES = ('cold', 'hot', 'switch')
QUESTIONS = {100: range(100), 20: range(0, 100, 11), 1: range(0, 100, 11)}
# Hash ordered Top-10 IDs instead of hardware-specific BLAS rounding.
REFERENCE = 'd2fad295bad71135d181f0d8e4352baba19e6d25529cbc82622fa127cb83c36e'
METRICS = ('open_ms', 'ms', 'cpu_ms', 'requests', 'body_bytes', 'lists', 'ranges')
PROFILE = ('manifest_us', 'wal_replay_us', 'io_queue_wait_us', 'partitions_probed',
           'partitions_fetched', 'partitions_cache_hit', 'candidates_stage1',
           'reranked_exact', 'ivf_window_hits')


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def number(x, integer=False):
    return type(x) is int or (not integer and type(x) is float and math.isfinite(x))


def eligible(doc, vis):
    check(isinstance(doc, str) and re.fullmatch('g[0-9]{7}', doc), ('invalid ID', doc))
    row = int(doc[1:])
    return row < N and (vis == 100 or (vis == 20 and row % 10 < 2)
                        or (vis == 1 and row % 100 == 0))


def ranking(data, vis):
    ids, scores = data['ids'], data['scores']
    check(isinstance(ids, list) and isinstance(scores, list)
          and len(ids) == len(scores) == K and len(set(ids)) == K, 'invalid Top-10')
    check(all(eligible(doc, vis) for doc in ids), ('filter or ID range', vis))
    check(all(number(x) and abs(x) <= 1 + TOLERANCE for x in scores), 'invalid cosine')
    check(scores == sorted(scores, reverse=True), 'scores not descending')
    return dict(zip(ids, scores, strict=True))


def load_gold(directory):
    raw = (directory / 'oracle.jsonl').read_bytes()
    manifest = directory / 'oracle.json'
    if manifest.exists():
        expected = json.loads(manifest.read_bytes())['files']['oracle.jsonl']
        check(hashlib.sha256(raw).hexdigest() == expected, 'oracle file mismatch')
    rows = [json.loads(line) for line in raw.splitlines()]
    check(len(rows) == 200, 'expected two disjoint 100-query sets')
    fingerprint = hashlib.sha256()
    answers = {}
    for i, r in enumerate(rows):
        check(r['index'] == i and r['id'] == f'q{i:05d}', ('query order', i))
        for vis in QUESTIONS:
            ref = ranking(r['gold'][str(vis)], vis)
            fingerprint.update((' '.join(ref) + '\n').encode())
            answers[i, vis] = ref
    check(fingerprint.hexdigest() == REFERENCE, 'unexpected reference ranking')
    return answers


def trial(record, gold):
    arm, rnd, vis, q = (record[k] for k in ('arm', 'round', 'vis', 'q'))
    check(arm in ARMS and all(type(i) is int for i in (rnd, vis, q))
          and rnd in ROUNDS and vis in QUESTIONS and q in QUESTIONS[vis], 'invalid trial key')
    opening = record['open_ms']
    check(number(opening) and opening >= 0, 'invalid open time')
    check(len(record['phases']) == 3, 'required phases: cold, hot, switch')
    rows = []
    for phase, item in zip(PHASES, record['phases'], strict=True):
        query = q + (100 if phase == 'switch' else 0)
        check(item.get('phase', phase) == phase and type(item['q']) is int
              and item['q'] == query, ('phase or question', phase, query))
        if phase == 'hot':
            cold = record['phases'][0]
            check(all(cold[k] == item[k] for k in ('ids', 'scores')), 'cold/hot ranking mismatch')
        returned = ranking(item, vis)
        truth = gold[query, vis]
        cutoff = min(truth.values())
        for doc, score in returned.items():
            if doc in truth:
                check(abs(truth[doc]-score) <= TOLERANCE, ('wrong exact score', doc))
            else:
                check(score <= cutoff + TOLERANCE, ('unexpected above-cutoff hit', doc))
        hits = len(returned.keys() & truth.keys())
        row = dict(arm=arm, round=rnd, vis=vis, phase=phase, q=query,
                   hits=hits, recall10=hits/K, open_ms=opening if phase == 'cold' else 0)
        for key in ('ms', 'cpu_ms', 'requests', 'body_bytes', 'lists', 'ranges', 'rss_kib'):
            x = item[key]
            check(number(x, key not in ('ms', 'cpu_ms')) and x >= 0, ('bad metric', key))
            row[key] = x
        check(row['ms'] > 0 and row['rss_kib'] > 0 and
              row['requests'] >= row['lists'] + row['ranges'], 'invalid totals')
        row['rss_mib'] = row.pop('rss_kib') / 1024
        profile = item['profile']
        check(isinstance(profile, dict), 'missing query profile')
        for key in PROFILE:
            value = profile.get(key)
            if value is not None:
                check(number(value, True) and value >= 0, ('profile', key))
            row[key] = value
        rows.append(row)
    return rows


def percentile(values, p):
    return sorted(values)[math.ceil(len(values)*p/100)-1]


def summary(rows):
    result = {'n': len(rows), 'recall10': sum(x['hits'] for x in rows)/(K*len(rows))}
    for key in METRICS + PROFILE:
        values = [row[key] for row in rows]
        if any(x is None for x in values):
            check(all(x is None for x in values), ('missing profile metrics', key))
            result[key] = None
        else:
            result[key] = statistics.fmean(values)
    for p in (50, 95, 99):
        result[f'p{p}_ms'] = percentile([row['ms'] for row in rows], p)
    result['rss_mib'] = max(row['rss_mib'] for row in rows)
    return result


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def wire(file, record, layout):
    traces = file.with_suffix('.json.gz').read_bytes()
    check(hashlib.sha256(traces).hexdigest() == record['wire_sha256'], 'changed trace')
    check(record['root'] == layout, 'different index')
    events = json.loads(gzip.decompress(traces))
    total = 0
    for phase in record['phases']:
        within = [e for e in events if phase['start_ns'] <= e['start_ns'] <= e['end_ns'] <= phase['end_ns']]
        total += len(within)
        check(phase['requests'] == len(within) and phase['body_bytes'] == sum(e['size'] for e in within)
              and phase['lists'] == sum(e['method']=='LIST' for e in within) > 0
              and phase['ranges'] == sum(e['method']=='RANGE' for e in within), 'wire accounting')
        check(all(e['end_ns']-e['start_ns'] >= 20_000_000 and
                  e['status'] == (206 if e['method']=='RANGE' else 200) for e in within), 'wire error')
        check((phase['end_ns']-phase['start_ns'])/1e6 == phase['ms'], 'elapsed time')
    check(total == len(events), 'unexpected traffic')


def verify(root, directory):
    gold = load_gold(directory)
    results = {}
    stable = {}
    for arm in ARMS:
        layout = hashlib.sha256((root / arm / 'layout.json').read_bytes()).hexdigest()
        for file in sorted((root / arm / 'results').glob('r*-v*-q*.json')):
            try:
                record = json.loads(file.read_bytes())
                wire(file, record, layout)
                key = (record['round'], record['vis'], record['q'])
                match = re.fullmatch(r'r([0-9]+)-v([0-9]+)-q([0-9]+)[.]json', file.name)
                check(record['arm'] == arm and match and tuple(map(int, match.groups())) == key,
                      'file and metadata differ')
                check((arm, *key) not in results, 'duplicate record')
                results[arm, *key] = trial(record, gold)
                for phase in record['phases']:
                    group = arm, key[1], phase['phase'], phase['q']
                    witness = tuple(phase[k] for k in ('ids', 'scores', 'requests', 'body_bytes'))
                    check(stable.setdefault(group, witness) == witness, ('round drift', group))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f'{file}: {exc}') from exc
    raw, overview, pairs = [], [], []
    for rnd, vis, phase in product(ROUNDS, QUESTIONS, PHASES):
        key = dict(round=rnd, vis=vis, phase=phase)
        groups = {}
        for arm in ARMS:
            rows = []
            for q in QUESTIONS[vis]:
                loc = (arm, rnd, vis, q)
                check(loc in results, ('missing', loc))
                rows.append(results[loc][PHASES.index(phase)])
            raw.extend(rows)
            groups[arm] = summary(rows)
            overview.append(dict(arm=arm, **key, **groups[arm]))
        a, b = groups['single'], groups['auto']
        pair = dict(**key, n=a['n'], single_recall10=a['recall10'], auto_recall10=b['recall10'],
                    delta_recall_pp=100*(b['recall10']-a['recall10']))
        for metric in METRICS + ('p50_ms', 'p95_ms', 'p99_ms', 'rss_mib'):
            x, y = a[metric], b[metric]
            pair['single_'+metric] = x
            pair['auto_'+metric] = y
            pair['delta_'+metric+'_pct'] = 100*(y/x-1) if x else None
        pairs.append(pair)
    check(len(raw) == 2160 and len(overview) == 54 and len(pairs) == 27, 'protocol mismatch')
    write(root / 'slice87_queries.csv', raw)
    write(root / 'slice87.csv', overview)
    write(root / 'slice87_paired.csv', pairs)
    print('Verified 720 matched input files and 2160 query phases.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--glove', type=Path, required=True)
    args = parser.parse_args()
    verify(args.root, args.glove)
