"""Verify the local routing protocol and the release sequence at three compaction widths."""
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


def protocol():
    meta=json.loads((BASE/'observations.json').read_bytes())
    assert meta['injection_ms']==20 and meta['real_hosts']==1 and meta['same_machine_containers']
    cases=rows('protocol89.csv')
    assert [int(x['width']) for x in cases]==[1,2,4]
    roots=rows('roots89.csv')
    assert len(roots)==45
    load=rows('load89.csv')
    assert len(load)>2 and all(int(b['time_ns'])>int(a['time_ns']) and int(b['usage_usec'])>=int(a['usage_usec'])
                              for a,b in zip(load,load[1:]))
    print('Concurrent workload. Samples:',len(load),'peak MinIO process count:',max(int(x['minio']) for x in load),
          'other compiler samples:',sum(int(x['compiler'])>0 for x in load))
    fingerprints=set()
    actions=['start','begin_import','accept_0','takeover','accept_1','publish','auto_split',
             'edit','begin_build','attach_0','attach_1','attach_2','attach_3','publish_compaction','auto_merge']
    for case in cases:
        width=int(case['width'])
        assert width*int(case['batches'])==4 and int(case['records_including_tombstones'])==15
        assert int(case['guests'])==28 and int(case['roots'])==15
        assert int(case['held_split'])==int(case['fenced_token'])==1
        assert int(case['repeat_receipts'])==6 and int(case['repeat_publications'])==2
        assert int(case['verified_documents'])==14 and int(case['worker_peak_kib'])>0
        assert math.isclose(float(case['worker_wall_ms'])*float(case['worker_rows_s']),15000)
        assert math.isclose(float(case['worker_wall_ms']),
            float(case['read_busy_ms'])+float(case['upload_busy_ms'])-float(case['read_upload_overlap_ms'])+
            float(case['outside_http_ms']),abs_tol=1e-5)
        history=[r for r in roots if int(r['width'])==width]
        assert [r['phase'] for r in history]==actions
        for i,r in enumerate(history,1):
            assert int(r['epoch'])==i
            assert int(r['directory_epoch'])==int(i>=7)+int(i>=15)
            assert int(r['floor'])==int(i>=6)+int(i>=14)
            assert int(r['pending'])==int(8<=i<14)
            assert int(r['published_runs'])==(0 if i<6 else 4 if i<14 else 7)
            assert int(r['published_records'])==(0 if i<6 else 12 if i<14 else 15)
            assert int(r['retired_visible'])==0
            if i in (3,5,6,10,11,12,13,14):
                assert int(r['retry_epoch'])==i
            if i in (3,4,5):
                assert int(r['token'])==(1 if i==3 else 2)
                assert r['first_part']==history[2]['first_part']!=''
        assert history[7]['wal_parts']=='2' and int(history[7]['wal_ops'])==5
        assert history[-1]['checked_text_vectors']==history[7]['checked_text_vectors']!=''
        fingerprints.add(history[-1]['checked_text_vectors'])
    assert len(fingerprints)==1
    print('Verified 84 local process records and 45 published roots across widths 1, 2 and 4.')


if __name__ == '__main__':
    protocol()
