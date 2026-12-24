"""Verify stored recall-only captures and shared queries of each remote capture."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
import sys

from verify_krbq_layouts import COUNTERS, load, require, validate_hits

SOURCE = '29879682763799874f2cad3abd2358bf1d0b6bdf76e41988805a41abe9c39508'


def read_oracle(folder, dim):
    meta = (folder/'source.json').read_bytes()
    require(sha256(meta).hexdigest() == SOURCE, 'different source contract')
    hashes = json.loads(meta)['sets'][dim]
    for name in ('ids.json','oracle.jsonl'):
        require(sha256((folder/dim/name).read_bytes()).hexdigest() == hashes[name], 'changed reference')
    ids = load(folder/dim/'ids.json')
    slots = {name:i for i,name in enumerate(ids[:99000])}
    truth = [json.loads(line) for line in (folder/dim/'oracle.jsonl').read_bytes().splitlines()]
    require(len(ids)==100000 and len(truth)==1000 and len(slots)==99000, 'wrong source size')
    for i, item in enumerate(truth):
        require(item['index']==i and item['id']==ids[i+99000] and item['id'] not in slots, 'wrong query split')
    return slots, truth


def check_hits(item, record, slots, truth):
    q = item['q']
    v = item['visibility']
    require(item['query_id']==truth[q]['id'] and item['truth']==truth[q]['gold'][str(v)], 'changed truth')
    for name,b,b100,*_ in record['results']:
        row = slots[name]
        require((b,b100)==(row%10,row%100), 'wrong bucket')
    return validate_hits(item,record)


def groups(folder, origin, local):
    run = load(folder/'run.json')
    layout = load(folder/'layout.json')
    dim = layout['dim']
    slots, truth = read_oracle(origin, dim)
    stats = defaultdict(list)
    checks = {}
    for i in range(run['start'],run['start']+run['n']):
        for v in run['visibility']:
            with gzip.open(folder/f'{i:04}-{v}.json.gz') as f:
                item = json.load(f)
            record = item['records'][0]
            check_hits(item,record,slots,truth)
            checks[i,v] = (record['results'],[record['profile'][k] for k in COUNTERS])
    if run.get('source')=='63G new':
        target = {"1536":{100:960,20:949,1:977},"1024":{100:964,20:991,1:998}}[dim]
        for v, wanted in target.items():
            hits = sum(len(set(truth[i]["gold"][str(v)]["ids"]) & {h[0] for h in r})
                       for (i,j),(r,_) in checks.items() if j==v)
            require(hits == wanted, f'63G mismatch {dim} {v}')
        return
    path = local/f"{dim}-{layout['layout']}"
    meta = load(path/'run.json')
    require(meta['n']==1000 and load(path/'complete.json')['records']==3000
            and meta['sdk']==run['sdk']['binary'] and meta['root']==layout['manifest_sha256']
            and meta['settings']==run['settings'], 'different local SDK, root or options')
    seen = set()
    with gzip.open(path/'results.jsonl.gz') as f:
        for line in f:
            row = json.loads(line)
            q,v = row['q'],row['visibility']
            require(0<=q<1000 and v in (1,20,100) and (q,v) not in seen, 'unexpected local query')
            seen.add((q,v))
            recall = check_hits(row,row,slots,truth)
            counters = [row['profile'][k] for k in COUNTERS]
            if (q,v) in checks:
                require(checks[q,v] == (row['results'], counters), f'local/remote difference {dim} {q} {v}')
            stats[v, 'main' if q<100 else 'confirmation'].append([recall,*counters])
    require(len(seen)==3000,'missing query')
    for (v,cut), rows in stats.items():
        metrics = dict(zip(('recall10', *COUNTERS), map(fmean,zip(*rows)), strict=True))
        yield dict(dim=dim, layout=layout['layout'], segments=len(layout['segments']), visibility=v,
                   split=cut, n=len(rows), **metrics)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('groups',type=Path,nargs='+')
    p.add_argument('--oracle',type=Path,default=Path('oracle'))
    p.add_argument('--local',type=Path,default=Path('local'))
    args = p.parse_args()
    results = [row for folder in args.groups for row in groups(folder,args.oracle,args.local)]
    unique = {}
    for row in results:
        key = (row['dim'],row['layout'],row['visibility'],row['split'])
        require(unique.setdefault(key,row)==row, 'inconsistent local replay')
    if results:
        writer = csv.DictWriter(sys.stdout,fieldnames=list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(unique.values())
