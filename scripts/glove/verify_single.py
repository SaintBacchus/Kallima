"""Additional single-segment sweep, distinct from the primary 4x comparison."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from verify_glove import ROUNDS, QUESTIONS, PHASES, check, load_gold, trial, summary, wire, write
from verify_expansion import pair, payload_signature


def main(root, reference, glove):
    previous = reference / '1/single'
    layout = sha256((previous/'layout.json').read_bytes()).hexdigest()
    rows = []
    stable = {}
    sdk = set()
    gold = load_gold(glove)
    for rnd in ROUNDS:
        for vis, questions in QUESTIONS.items():
            for factor in (1, 8):
                directory = root / str(factor) / 'single'
                check(sha256((directory/'layout.json').read_bytes()).hexdigest() == layout, 'different layout')
                phases = {k: [] for k in PHASES}
                for q in questions:
                    name = Path('results') / f'r{rnd}-v{vis}-q{q}.json'
                    origin = json.loads((previous/name).read_bytes())
                    record = json.loads((directory/name).read_bytes())
                    check((record['arm'], record['round'], record['vis'], record['q'], record['factor'])
                          == ('single', rnd, vis, q, factor), 'trial key')
                    wire(directory/name, record, layout)
                    sdk.update([record['sdk'], origin['sdk']])
                    if factor == 1 or vis != 100:
                        check(payload_signature(directory/name, record) == payload_signature(previous/name, origin),
                              'default or filtered request drift')
                    for i, r in enumerate(trial(record, gold)):
                        phase = record['phases'][i]
                        sig = tuple(phase[k] for k in ('ids', 'scores', 'requests', 'body_bytes'))
                        key = (factor, vis, q, r['phase'])
                        check(stable.setdefault(key, sig) == sig, 'round drift')
                        if factor == 1 or vis != 100:
                            check(all(phase[k] == origin['phases'][i][k] for k in
                                      ('ids', 'scores', 'requests', 'body_bytes')), 'baseline drift')
                        else:
                            check(phase['profile']['partitions_probed'] == 384 and
                                  phase['profile']['reranked_exact'] == 256 and
                                  phase['profile']['candidates_stage1'] == 256, 'unbounded expansion')
                        check(phase['profile']['range_peak_inflight'] <= 4, 'Range concurrency')
                        if r['phase'] == 'hot':
                            check(phase['requests'] == phase['lists'] == 1, 'hot repeat')
                        phases[r['phase']].append(r)
                for phase, samples in phases.items():
                    rows.append(dict(multiplier=factor, arm='single', round=rnd, vis=vis, phase=phase,
                                     **summary(samples)))
    check(len(sdk) == 1 and len(stable) == 720, 'different SDK or trial count')
    pairs = [pair([r for r in rows if r['vis'] == vis and r['phase'] == ph], 'single', vis, ph, 8)
             for vis in QUESTIONS for ph in PHASES]
    write(root/'slice91_single.csv', rows)
    write(root/'slice91_single_paired.csv', pairs)
    print('Verified 2,160 additional phases')
    for row in pairs[:3]:
        print(row['phase'], row['base_recall10'], row['expanded_recall10'], row['expanded_requests'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--glove', type=Path, required=True)
    opts = parser.parse_args()
    main(opts.root, opts.reference, opts.glove)
