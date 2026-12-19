"""Per-start sufficient statistics for the registered primary contrasts."""
import gzip
import sys

import numpy as np
from engine import HERE
from report import D,U,V,agree,JUMP
from run import block,starts


def lines():
    keys='age index localNp localN localJp localJ localDp localD signed sqerr energy absA absN absI UA VA UB VB UP VP indA indN eSign outsideA outsideN'
    yield keys
    for name,t in [('primary',1536),('late',4096)]:
        for j in starts(name):
            p,o=block(name,'forecast',j),block(name,'observe',j)
            f=p['lf'][:,0]
            x=o['first'].mean(1)
            n,a,i,bperm,b=o['paired'].transpose(2,0,1,3)[:5]
            y=a[:,:,D]
            pred=p['forecast'][:,:,0]
            e=o['edge'][:,:,0]
            rows=[np.full(len(y),t),o['idx'],f[:,0,U:V+1].sum(1),x[:,0,U:V+1].sum(1),
                  f[:,1,U:V+1].sum(1),x[:,1,U:V+1].sum(1),f[:,1,D],x[:,1,D],agree(y,pred),
                  (y-pred)**2,y**2,abs(y),abs(n[:,:,D]),abs(i[:,:,D]),a[:,:,U],a[:,:,V],
                  b[:,:,U],b[:,:,V],bperm[:,:,U],bperm[:,:,V],o['indep'][:,1,U],o['indep'][:,0,U],
                  agree(e[:,:,5],e[:,:,6]),abs(y-a[:,:,JUMP]),abs(n[:,:,D]-n[:,:,JUMP])]
            assert len(rows)==len(keys.split())
            for row in np.array([v.reshape(len(y),-1).mean(1) for v in rows]).T:
                yield ' '.join('%.12g'%u for u in row)


if __name__=='__main__':
    content=('\n'.join(lines())+'\n').encode()
    path=HERE/'cases.txt.gz'
    if '--write' in sys.argv:
        path.write_bytes(gzip.compress(content,mtime=0))
    else:
        assert gzip.decompress(path.read_bytes())==content
    print('Verified per-start summaries',content.count(b'\n')-1)
