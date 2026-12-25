"""Exhaustive streamed cosine Top-10 references for ANN-order GloVe Twitter 100."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from prepare_glove import DIM, N, TEST, SHA256, check, digest, encode

Q, K, BATCH = 200, 10, 8192
GROUPS = (100, 20, 1)


def unit(x, dtype):
    matrix = np.asarray(x, dtype=dtype)
    norm = np.sqrt(np.sum(matrix*matrix, axis=1, dtype=dtype))
    check((np.isfinite(norm) & (norm>0)).all(), 'invalid norm')
    return matrix/norm[:,None]


def compute(root,dtype):
    train=np.load(root/'train.npy', mmap_mode='r', allow_pickle=False)
    test=np.load(root/'test.npy', mmap_mode='r', allow_pickle=False)
    check(train.shape==(N,DIM) and test.shape==(TEST,DIM) and
          train.dtype==test.dtype==np.dtype('<f4'), 'wrong input shape or dtype')
    q=unit(test[:Q],dtype)
    results={v:[[] for _ in range(Q)] for v in GROUPS}
    counts={v:0 for v in GROUPS}
    normalized=hashlib.sha256()
    normalized_query=hashlib.sha256(q).hexdigest()
    for base in range(0,N,BATCH):
        block=unit(train[base:base+BATCH],dtype)
        normalized.update(block)
        scores=q@block.T
        check(np.isfinite(scores).all(),'nonfinite score')
        idx=np.arange(len(block))
        pos=idx+base
        groups={100:idx,20:idx[pos%10<2],1:idx[pos%100==0]}
        for v,eligible in groups.items():
            counts[v]+=len(eligible)
            take=min(K,len(eligible))
            if not take:continue
            for i,row in enumerate(scores):
                subset=row[eligible]
                threshold=np.partition(subset,len(subset)-take)[len(subset)-take]
                near=eligible[subset>=threshold]
                # Include all kth-score ties; fixed-width IDs have index order.
                hits=[(-float(row[j]),int(j+base)) for j in near]
                results[v][i]=sorted(results[v][i]+hits)[:K]
    check(counts=={100: N,20:2*(N//10)+min(N%10,2),1:(N+99)//100},'eligibility counts')
    rows=[]
    for i in range(Q):
        gold={}
        for v,lists in results.items():
            hits=lists[i]
            ids=[f'g{j:07d}' for _,j in hits]
            check(len(set(ids))==K,'missing neighbors')
            gold[str(v)]=dict(ids=ids,scores=[-s for s,_ in hits],row_indices=[j for _,j in hits])
        rows.append(dict(index=i,id=f'q{i:05d}',gold=gold))
    return rows,counts,normalized.hexdigest(),normalized_query


def verify(root):
    report=json.loads((root/'input.json').read_bytes())
    check(report['sha256']==SHA256 and (report['train'],report['test'])==(N,TEST),'wrong release')
    for name,value in report['files'].items():
        check(digest(root/name)==value,('changed input',name))
    t0=time.monotonic()
    rows,counts,ntrain,nquery=compute(root,np.float32)
    print('f32 complete seconds',round(time.monotonic()-t0,2),flush=True)
    other,_,_,_=compute(root,np.float64)
    print('f64 complete seconds',round(time.monotonic()-t0,2),flush=True)
    diff=[]
    for a,b in zip(rows,other,strict=True):
        for vis in a['gold']:
            x=a['gold'][vis]['ids'];y=b['gold'][vis]['ids']
            if x!=y:
                diff.append(dict(index=a['index'],visibility=int(vis),set_changed=set(x)!=set(y),f32=x,f64=y))
    check(len(rows)==200,'query population')
    outputs={
        'oracle.jsonl':''.join(encode(row) for row in rows),
        'oracle_f64.jsonl':''.join(encode(row) for row in other),
        'oracle_main.jsonl':''.join(encode(row) for row in rows[:100]),
        'oracle_switch.jsonl':''.join(encode(row) for row in rows[100:]),
    }
    for vis in GROUPS:
        outputs[f'oracle_{vis}.jsonl']=''.join(encode(dict(index=r['index'],id=r['id'],**r['gold'][str(vis)]))
                                            for r in rows)
    hashes={name:hashlib.sha256(text.encode()).hexdigest() for name,text in outputs.items()}
    summary=dict(input_sha256=digest(root/'input.json'),top_k=K,metric='cosine',
                 normalization='f32 row / sqrt(f32 sum of row squares), then f32 matrix product',
                 order='score descending, then training ID ascending, exhaustive over each eligible set',
                 counts=counts,query_order={'main':'test[0:100]','switch':'test[100:200]'},
                 filters={'100':'all','20':'train row i % 10 < 2','1':'train row i % 100 == 0'},
                 normalized_train_sha256=ntrain,normalized_queries_sha256=nquery,batch=BATCH,
                 numpy=np.__version__,f64_check='same f32 inputs normalized and scored in f64',
                 differing_orders=len(diff),differing_sets=sum(d['set_changed'] for d in diff),
                 differences=diff,files=hashes)
    outputs['oracle.json']=encode(summary)
    for name,text in outputs.items():
        p=root/name
        if p.exists():
            check(p.read_bytes()==text.encode(),('changed reference',name))
        else:
            p.write_bytes(text.encode())
    print('verified',counts,'different f64 orders/sets',len(diff),summary['differing_sets'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    verify(parser.parse_args().directory)
