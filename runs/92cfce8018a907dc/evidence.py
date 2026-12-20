"""Pin machine-readable evidence and compare the deterministic replay."""
import gzip
import hashlib
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
RAW=HERE/'raw'
SETS='seal moments projection full ref conditional gates scalar orbit transfer_pred transfer_truth replicate ages'.split()


def subset(raw,name):
    jobs={(0,0,1),(0,0,2),(2,32,0),(5,7,2)}
    if name.startswith('transfer'):
        jobs.add((2,7,1))
    if name=='ages':
        jobs={(0,t,s) for t in (0,2**30) for s in range(3)}
    out=[]
    for line in raw.splitlines(keepends=True):
        if not line[0:1].isdigit() or tuple(map(int,line.split(b'\t',3)[:3])) in jobs:
            out.append(line)
    return b''.join(out)


def main(mode,where):
    if mode=='pack':
        RAW.mkdir(exist_ok=True)
    for name in SETS:
        p=RAW/(name+'.tsv.gz')
        v=(HERE/where/(name+'.tsv')).read_bytes()
        if mode=='pack':
            p.write_bytes(gzip.compress(v,compresslevel=9,mtime=0))
        expected=gzip.decompress(p.read_bytes())
        if mode=='quick':
            expected=subset(expected,name)
        if v!=expected:
            raise ValueError('replay discrepancy: '+name)
        print(f'{name:16s} {len(v.splitlines()):6d} rows  {hashlib.sha256(v).hexdigest()}')


if __name__=='__main__':
    main(*sys.argv[1:])
