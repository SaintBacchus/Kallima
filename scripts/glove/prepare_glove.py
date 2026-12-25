"""Prepare the public Gensim GloVe Twitter 100 release in ANN Benchmarks split order."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

ARCHIVE = 'glove-twitter-100.gz'
URL = 'https://github.com/piskvorky/gensim-data/releases/download/glove-twitter-100/' + ARCHIVE
LIST = 'https://github.com/piskvorky/gensim-data/blob/bd93f51f7536dbf84f194cd8a81c0644b7b95b41/list.json'
SPLITTER = 'https://github.com/erikbern/ann-benchmarks/blob/2e081ad32c1eccab72dcb739ad886c310b90f715/ann_benchmarks/datasets.py#L190-L225'
SIZE = 405_932_991
MD5 = 'b04f7bed38756d64cf55b58ce7e97b15'
SHA256 = '0b6c9522eccf92887b280bf2754c8e79cb82cb0c953125a75333dbae49d42288'
TOTAL, DIM, TEST = 1_193_514, 100, 10_000
N = TOTAL - TEST
SEED = 1


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path, algo='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f, algo).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'


def prepare(root):
    file = root / ARCHIVE
    check(file.stat().st_size == SIZE and digest(file) == SHA256 and digest(file, 'md5') == MD5,
          'wrong Gensim release')
    # sklearn ShuffleSplit for an integer test_size takes the first test_size
    # elements of RandomState(seed).permutation, then all remaining indices.
    perm = np.random.RandomState(SEED).permutation(TOTAL)
    inv = np.empty(TOTAL, dtype=np.int64)
    inv[perm] = np.arange(TOTAL)
    names = []
    blocks = {}
    for key, indices in [('test', perm[:TEST]), ('train', perm[TEST:])]:
        blocks[key] = np.lib.format.open_memmap(
            root / (key + '.npy'), mode='w+', dtype='<f4', shape=(len(indices), DIM))
        np.save(root / (key + '_index.npy'), indices.astype('<i8'), allow_pickle=False)
    vector_keys = np.empty(TOTAL, dtype='V32')
    name_keys = np.empty(TOTAL, dtype='V32')
    zero = []
    t0 = time.monotonic()
    with gzip.open(file, 'rb') as f:
        check(f.readline().strip() == b'1193514 100', 'bad GloVe header')
        for row, line in enumerate(f):
            word, values = line.strip().split(maxsplit=1)
            text = word.decode('utf-8')
            vector = np.fromstring(values, dtype='<f8', sep=' ').astype('<f4')
            check(row < TOTAL and len(vector) == DIM and np.isfinite(vector).all() and text, ('invalid row', row))
            if not np.any(vector):
                zero.append(row)
            dst = int(inv[row])
            names.append(text)
            vector_keys[row] = hashlib.sha256(vector).digest()
            name_keys[row] = hashlib.sha256(word).digest()
            if dst < TEST:
                blocks['test'][dst] = vector
            else:
                blocks['train'][dst - TEST] = vector
            if len(names) % 100_000 == 0:
                print('rows',len(names),'elapsed',round(time.monotonic() - t0,1),flush=True)
    check(len(names) == TOTAL, 'truncated GloVe release')
    for block in blocks.values():
        block.flush()
    for key, indices in [('test', perm[:TEST]), ('train', perm[TEST:])]:
        with (root / (key + '.jsonl')).open('w',encoding='utf-8',newline='\n') as out:
            for idx in indices:
                out.write(encode(names[idx]))
    del names
    duplicates = {}
    for key, values in [('word', name_keys), ('vector', vector_keys)]:
        keys = values.argsort(kind='stable')
        same = values[keys[:-1]] == values[keys[1:]]
        duplicates[key] = list(zip(keys[:-1][same].tolist(),keys[1:][same].tolist(),strict=True))
    print('zeros',len(zero),'duplicates',{k:len(v) for k,v in duplicates.items()},flush=True)
    duplicate_report = {'pairs_by_original_row':duplicates,'zero_rows':zero}
    (root / 'duplicates.json').write_text(encode(duplicate_report))
    outfiles = ['train.npy','test.npy','train_index.npy','test_index.npy','train.jsonl','test.jsonl','duplicates.json']
    report = dict(url=URL, metadata=LIST, split_reference=SPLITTER, bytes=SIZE, sha256=SHA256, md5=MD5,
                  dimensions=DIM, train=N, test=TEST, test_size=TEST, random_state=SEED, numpy=np.__version__,
                  split='RandomState(1).permutation(1193514): test [0:10000], train [10000:]',
                  ids={'train':'g{row:07d}', 'test':'q{row:05d}'}, original_row_base=0,
                  text='one unmodified UTF-8 vocabulary token, JSON string per row',
                  vectors='decimal text to f64 then little-endian f32, no persisted normalization',
                  files={name:digest(root / name) for name in outfiles})
    check(not zero, 'zero vectors in release')
    check(not duplicates['word'], 'duplicate tokens in release')
    check(not duplicates['vector'], 'duplicate vectors in release')
    (root / 'input.json').write_text(encode(report))
    print('verified',root,round(time.monotonic()-t0,1),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    prepare(parser.parse_args().directory)
