"""Recompute the 10M single-host resource gates and the historical deltas."""
import csv
import json
import math
from pathlib import Path
import re

BASE=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Enable Python assertions')


def rows(name):
    with (BASE/name).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def scale():
    records=rows('phases90.csv')
    phases={r['name']:r for r in records}
    assert len(records)==len(phases)==234
    mixed=['cold_open','seed','split']
    for i in range(1,11):
        mixed.extend([f'mixed_write_{i:02}',f'mixed_view_{i:02}'])
        mixed.extend(f'mixed_read_{j:03}' for j in range(10*i-9,10*i+1))
    mixed.extend(['merge','backpressure','build_begin','build_first','build_pause'])
    recover=['recover_open','takeover','rebuild','publish','idle','steady_open']
    recover.extend(f'steady_read_{i:03}' for i in range(1,101))
    assert list(phases)==mixed+recover
    assert all(r['step']==('mixed' if i<len(mixed) else 'recover')
               and r['group']==re.sub(r'_[0-9]+$','',r['name']) for i,r in enumerate(records))
    wire=rows('wire90.csv')
    assert [w['name'] for w in wire]==mixed+recover+['kill_to_idle']
    for w in wire:
        keys=recover[:5] if w['name']=='kill_to_idle' else [w['name']]
        http=sum(int(phases[k]['http']) for k in keys)
        assert http==int(w['http'])>=int(w['manifest_gets'])>=int(w['distinct_manifests'])>=0
        assert int(w['manifest_gets'])-int(w['distinct_manifests'])==int(w['manifest_repeats'])
        assert float(w['relay_sum_ms'])>=20*http
        assert float(w['relay_sum_ms'])>=float(w['relay_max_ms'])>=float(w['relay_p99_ms'])>=float(w['relay_p50_ms'])>=0
    assert sum(int(w['manifest_gets']) for w in wire if w['name'] in recover[:5])==int(wire[-1]['manifest_gets'])
    summary=rows('scale90.csv')
    assert len({r['group'] for r in summary})==len(summary)
    assert {r['group'] for r in summary}=={'total'}|{r['group'] for r in records}
    for r in summary:
        group=[x for x in records if x['group']==r['group'] or r['group']=='total']
        assert len(group)==int(r['n'])>0
        for k in ('http','upload','download','ranges','range_bytes','kseg_bytes','kpi_bytes','put','lists','samples','ms','cpu_ms'):
            assert math.isclose(float(r[k]),sum(float(x[k]) for x in group))
        for k in ('rss_kib','allocated','logical','pending'):
            assert int(r[k])==max(int(x[k]) for x in group)
        assert int(r['last_pending'])==int(group[-1]['pending'])
        ts=sorted(float(x['ms']) for x in group)
        for p in (50,95,99,100):
            assert float(r[f'p{p}_ms'])==ts[math.ceil(p*len(ts)/100)-1]
    bygroup={r['group']:r for r in summary}
    assert int(bygroup['total']['pending'])==10 and int(bygroup['total']['last_pending'])==0
    for g,n in [('mixed_read',100),('steady_read',100),('mixed_write',10)]:
        assert int(bygroup[g]['n'])==n
    assert int(phases['cold_open']['epoch'])==12 and int(phases['publish']['epoch'])==29
    assert all(int(phases['cold_open'][k])==0 for k in ('kseg_bytes','kpi_bytes'))
    assert int(phases['backpressure']['pending'])==10 and int(phases['backpressure']['put'])==0
    assert all(int(phases[k]['pending'])==10 for k in ('build_pause','recover_open','takeover','rebuild'))
    assert all(int(phases[k]['pending'])==0 for k in ('publish','idle','steady_open'))
    limits={'process_peak_kib':524288,'sampled_temp_bytes':1<<30,'process_cold_start_ms':3000,
            'mixed_read_p99_ms':3000,'steady_read_p99_ms':3000,'mixed_write_p99_ms':8000,
            'split_ms':10000,'merge_ms':10000,'kill_to_takeover_ms':30000,'kill_to_publish_ms':30000,
            'kill_to_idle_ms':30000}
    meta=json.loads((BASE/'observations.json').read_bytes())
    assert meta['source_rows']==10000000 and meta['sleeping_objects']==20000 and meta['injection_ms']==20
    assert meta['monitor_interval_ms']==25 and meta['recovered_token']==meta['original_token']+1==2
    assert meta['old_ticket_rejected'] and meta['old_objects_written']==0 and meta['fork_objects']==24
    assert meta['real_hosts']==1 and meta['same_machine_containers'] is True
    assert meta['corpus_utf8_bytes']==1170329989
    assert meta['original_inventory']==meta['final_inventory']
    samples=[r for r in rows('monitor90.csv') if meta['start_ns']<=int(r['monotonic_ns'])<=meta['end_ns']]
    assert len(samples)>1
    for a,b in zip(samples,samples[1:]):
        assert int(b['monotonic_ns'])>int(a['monotonic_ns'])
        assert all(int(b[k])>=int(a[k]) for k in ('throttled_usec','usage_usec'))
    def change(k):
        return int(samples[-1][k])-int(samples[0][k])
    mean=change('usage_usec')*1e3/change('monotonic_ns')
    busy=sum(int(r['compilers'])+int(r['cargo'])>0 for r in samples)
    print(f'10M host cgroup: compiler/Cargo samples {busy}/{len(samples)}, mean CPU {mean:.3f} cores, '
          f'throttling counter delta {change("throttled_usec")/1e6:.3f} s.')
    observed=dict(process_peak_kib=max(int(r['rss_kib']) for r in records),
        sampled_temp_bytes=max(max(int(r['logical']),int(r['allocated'])) for r in records),
        process_cold_start_ms=(meta['first_view_ns']-meta['start_ns'])/1e6,
        **{k+'_p99_ms':float(bygroup[k]['p99_ms']) for k in ('mixed_read','steady_read','mixed_write')},
        **{k+'_ms':float(phases[k]['ms']) for k in ('split','merge')},
        **{f'kill_to_{k}_ms':float(phases[k]['since_kill_ms']) for k in ('takeover','publish','idle')})
    assert observed.keys()==limits.keys()
    comparison=rows('comparison90.csv')
    expected={**observed,**{k:float(bygroup['total'][k]) for k in (
        'http','download','upload','ranges','range_bytes','kseg_bytes','kpi_bytes','ms','cpu_ms')}}
    assert len(comparison)==len(expected)
    assert {r['metric'] for r in comparison}==set(expected)
    old=meta['historical_release_archives']
    assert old['load']['samples']==old['load']['busy']>0 and old['quiet']['busy']==0
    for row in comparison:
        k=row['metric']
        assert math.isclose(float(row['current90']),expected[k],abs_tol=1e-6)
        assert min(float(row[label]) for label in ('quiet77','load77'))>0
        change=100*(expected[k]/float(row['quiet77'])-1)
        assert math.isclose(change,float(row['change_from_quiet_pct']),abs_tol=1e-6)
    budget=rows('budget90.csv')
    assert len(budget)==11 and {r['metric'] for r in budget}==set(limits)
    failed=[]
    for row in budget:
        k=row['metric']
        assert math.isclose(float(row['actual']),observed[k],abs_tol=1e-6)
        assert float(row['limit'])==limits[k]
        assert math.isclose(float(row['delta']),float(row['actual'])-limits[k],abs_tol=1e-6)
        assert (row['ok']=='True')==(observed[k]<=limits[k])
        if observed[k]>limits[k]:
            failed.append(k)
    print('10M single-host resource checks passed',11-len(failed),'of 11.')
    print('No 100M/1B qualification or multi-host speedup claim.')
    if failed:
        print('Over budget:',', '.join(failed))
        raise SystemExit(2)


if __name__ == '__main__':
    scale()
