"""Replay two paired GloVe runs on identical indexes and check the optional low-dimensional probe budget."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import csv
import gzip
import json
import statistics

from verify_glove import ARMS, ROUNDS, QUESTIONS, PHASES, check, verify, write


def payload_signature(path, record):
    # Re-upload changes timestamps in compressed LIST responses. Check
    # actual object and Range reads independently of listing body lengths.
    data = path.with_suffix('.json.gz').read_bytes()
    check(sha256(data).hexdigest() == record['wire_sha256'], 'trace digest mismatch')
    events = json.loads(gzip.decompress(data))
    return [sorted((e['method'], e['key'], e.get('span'), e['size']) for e in events
                   if e['method'] != 'LIST' and phase['start_ns'] <= e['start_ns'] < phase['end_ns'])
            for phase in record['phases']]


def replay(root, glove, previous):
    rows = []
    sdk = set()
    for factor in (1, 4):
        folder = root / str(factor)
        verify(folder, glove)
        with (folder / 'slice87.csv').open() as f:
            for row in csv.DictReader(f):
                rows.append(dict(multiplier=factor, **row))
    pairs = []
    for arm in ARMS:
        layout = (root / arm / 'layout.json').read_bytes()
        check(all((root / str(i) / arm / 'layout.json').read_bytes() == layout for i in (1, 4)),
              'index mismatch')
        if previous:
            check((previous / arm / 'layout.json').read_bytes() == layout, 'different historical index')
        for rnd in ROUNDS:
            for visible, questions in QUESTIONS.items():
                for q in questions:
                    path = Path(arm) / 'results' / f'r{rnd}-v{visible}-q{q}.json'
                    trials = []
                    for factor in (1, 4):
                        t = json.loads((root / str(factor) / path).read_bytes())
                        sdk.add(t['sdk'])
                        check(t['factor'] == factor and t['root'] == sha256(layout).hexdigest(), 'wrong setting')
                        trials.append(t)
                    if previous:
                        hist = json.loads((previous / path).read_bytes())
                        check(payload_signature(previous / path, hist)
                              == payload_signature(root / '1' / path, trials[0]), ('changed object reads', path))
                    for j, phase in enumerate(PHASES):
                        a, b = [t['phases'][j] for t in trials]
                        check(all(p['profile']['range_peak_inflight'] <= 4 for p in (a, b)), 'Range width')
                        if phase == 'hot':
                            check(all(p['requests'] == p['lists'] == 1 for p in (a, b)), 'strong repeat')
                        invariant = ('ids', 'scores', 'requests', 'ranges')
                        if previous:
                            check(all(hist['phases'][j][k] == a[k] for k in invariant), ('baseline drift', path, phase))
                        if visible != 100:
                            check(all(a[k] == b[k] for k in invariant + ('body_bytes',)), ('filter drift', path))
                        else:
                            leaves = (48 if arm == 'single' else 178)
                            pa, pb = [p['profile'] for p in (a, b)]
                            check(pa['partitions_probed'] == leaves and pb['partitions_probed'] == 4 * leaves,
                                  ('wrong leaf count', path, phase))
                            expected = 256 if arm == 'single' else 320
                            check(pb['candidates_stage1'] == pb['reranked_exact'] == expected, 'candidate cap')
    check(len(sdk) == 1, 'measurements used different SDKs')
    for arm in ARMS:
        for visible in QUESTIONS:
            for phase in PHASES:
                subset = [r for r in rows if r['arm'] == arm and int(r['vis']) == visible and r['phase'] == phase]
                pairs.append(pair(subset, arm, visible, phase))
    write(root / 'slice91.csv', rows)
    write(root / 'slice91_paired.csv', pairs)
    print('Verified 4,320 phases from SDK', sdk.pop())
    for r in pairs:
        if r['vis'] == 100:
            print(r['arm'], r['phase'], r['base_recall10'], r['expanded_recall10'],
                  round(r['base_requests'], 2), round(r['expanded_requests'], 2),
                  round(r['base_p95_ms'], 1), round(r['expanded_p95_ms'], 1))


def pair(subset, arm, visible, phase, multiplier=4):
    out = dict(arm=arm, vis=visible, phase=phase)
    for k in ['recall10', 'requests', 'body_bytes', 'p50_ms', 'p95_ms', 'p99_ms',
              'rss_mib', 'partitions_probed', 'reranked_exact']:
        a, b = [[float(r[k]) for r in subset if r['multiplier'] == i] for i in (1, multiplier)]
        check(len(a) == len(b) == 3, 'expected three pairs')
        out['base_'+k] = statistics.median(a)
        out['expanded_'+k] = statistics.median(b)
        if k == 'recall10':
            out['delta_recall_pp'] = 100 * statistics.median(y-x for x, y in zip(a, b))
        else:
            out['delta_'+k+'_pct'] = 100 * statistics.median(y/x-1 for x, y in zip(a, b)) if all(a) else None
    return out


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--glove', type=Path, required=True)
    p.add_argument('--previous', type=Path)
    args = p.parse_args()
    replay(args.root, args.glove, args.previous)
