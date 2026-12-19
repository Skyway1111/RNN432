"""Per-start sufficient statistics for the registered primary contrasts."""
import gzip
import sys

import numpy as np
from engine import HERE
from experiment import ARMS
from report import D,U,V,agree,JUMP
from run import block,starts


def lines():
    keys='age index localNp localN localJp localJ localDp localD signed sqerr energy absA absN absI UA VA UB VB UP VP indA indN eSign outsideA outsideN'
    rivals='GFHDRT'
    keys+=' absA0'+''.join(f' abs{k}0' for k in rivals)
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
            rows.extend(abs(o['allpost'][:,ARMS.index(k),D]) for k in 'A'+rivals)
            assert len(rows)==len(keys.split())
            for row in np.array([v.reshape(len(y),-1).mean(1) for v in rows]).T:
                yield ' '.join('%.12g'%u for u in row)


def columns():
    from couple import load
    from pair_report import cross
    p=load('primary','forecast')
    o=load('primary','outcome')['observed'][:,:,1]
    yield ('selector index column a b mass gapPred varPredH varPredL hSign '
           'gap2H gap2L flipsH flipsL massH massL UH UL varH varL independentH independentL')
    gap=o[:,:,:2,:2]
    var=(gap**2).mean((1,3))-cross(gap,gap)
    delta=gap[:,:,:,1]-gap[:,:,:,0]
    hit=agree(delta[:,:,0],p['direct'][:,:,0]).mean(1)
    a,b=p['pair'].T
    win=o[:,:,:2,2:4]
    flips=2*cross(win==a[:,None,None,None],win==b[:,None,None,None])
    for i in range(len(a)):
        row=np.r_[p['selector'][i],p['idx'][i],p['column'][i],a[i],b[i],p['mass'][i],p['mean'][i],
                  p['variance'][i,:2],hit[i],(delta[i]**2).mean(0),o[i,:,:2,4:7].mean(0).T.ravel(),
                  var[i],flips[i]]
        yield ' '.join('%.12g'%u for u in row)


def check(name,source):
    content=('\n'.join(source())+'\n').encode()
    path=HERE/(name+'.txt.gz')
    if '--write' in sys.argv:
        path.write_bytes(gzip.compress(content,mtime=0))
    else:
        assert gzip.decompress(path.read_bytes())==content
    print('Verified',name,'per-start summaries',content.count(b'\n')-1)


if __name__=='__main__':
    check('cases',lines)
    check('columns',columns)
