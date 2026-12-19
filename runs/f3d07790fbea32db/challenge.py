"""Does any matched response survive exchanging answers? Does calibration explain the cap?"""
from time import process_time
import sys

import numpy as np

from data import END, choices, normal, weights
from diagnostics import resample
from fit import ARCHIVE, predict
from learn import pin
from stats import header, ratio, row

KEYS = ('P','T','Wide','S')


def intervals(z, p, y):
    r = np.arange(len(y))
    d = p[r,y,None]-p
    b = np.divide(z-z[r,y,None],d,where=d!=0,out=np.zeros_like(z))
    lower = np.max(np.where(d>0,b,-np.inf),1)
    upper = np.min(np.where(d<0,b,np.inf),1)
    return lower, upper


def maximum(z,p,y):
    lo,hi = intervals(z,p,y)
    valid = lo<hi
    a = lo[valid & np.isfinite(lo)]
    b = hi[valid & np.isfinite(hi)]
    points,index = np.unique(np.r_[a,b],return_inverse=True)
    delta = np.bincount(index, np.r_[np.ones_like(a),-np.ones_like(b)])
    counts = (valid & ~np.isfinite(lo)).sum()+np.r_[0,delta.cumsum()]
    mids = np.r_[points[0]-1,(points[1:]+points[:-1])*.5,points[-1]+1]
    best = counts==counts.max()
    shift = mids[best][np.argmin(abs(mids[best]))]
    assert ((z+shift*p).argmax(1)==y).sum()==counts.max()
    return shift


def same_mass(z, p, task, target):
    # Above each row's threshold the student agrees with sorting forever.
    t,_ = intervals(z,p,task)
    k = len(z)-target
    assert 0<k<len(z)
    b = np.partition(t,[k-1,k])
    shift = (b[k-1]+b[k])*.5
    assert ((z+shift*p).argmax(1)!=task).sum()==target
    return shift


def calibrate():
    x = normal(1764001,65536)
    base = pin(x)
    task = x.argsort(1)[:,-2]
    assert np.array_equal(base.argmax(1),task)
    shifts = {}
    print('calibration independent 1764001 n=65536. Best uses teacher argmax. Mass uses only inputs and student scores.')
    for name in ARCHIVE:
        y = choices(weights(name),x)
        s = predict('main',name,END,'S',x)
        count = (s.argmax(1)!=task).sum()
        for k in KEYS:
            z = s if k=='S' else predict('main',name,END,k,x)
            m = 0. if k=='S' else same_mass(z,base,task,count)
            a = maximum(z,base,y)
            shifts[name,k] = (0.,m,a)
            print('cal shift',name,k,'count',count,'mass/best',m,a, flush=True)
    x = np.vstack([normal(s,65536) for s in (1769100,1769101)])
    base = pin(x)
    ans = x.argsort(1)[:, -2]
    out = {}
    for k in KEYS:
        z = np.stack([predict('main',name,END,k,x) for name in ARCHIVE])
        for j,key in enumerate(('base','mass','best')):
            d = np.array([shifts[name,k][j] for name in ARCHIVE])
            out[k+'-'+key] = (z+d[:,None,None]*base).argmax(2)
    y = np.stack([choices(weights(name),x) for name in ARCHIVE])
    stat = {k:row('new '+k,y,ans,p,keep=True) for k,p in out.items()}
    gap = np.diff(np.sort(x,1)[:,-3:],axis=1).min(1)
    for k in ('P-mass','P-best','Wide-mass','Wide-best','T-mass','T-best'):
        print('challenge S-base minus',k)
        for key in ('A','R','Q','F1'):
            print('CI',key,(stat['S-base'][key]-stat[k][key]).show())
        for tag,use in (('near',gap<.1),('far',gap>=.1)):
            a = row(tag+' S',y,ans,out['S-base'],use,True)
            b = row(tag+' '+k,y,ans,out[k],use,True)
            print('CI',tag,'R',(a['R']-b['R']).show())


def signs(y,p):
    hit = y==p
    swapped = y==p[:,::-1]
    ch = y[:,0]!=y[:,1]
    d = hit.mean(1)-swapped.mean(1)
    m = hit.all(1)&ch
    v = swapped.all(1)&ch
    assert not np.any((~ch)&(d!=0))
    return dict(same=ratio(hit),exchanged=ratio(swapped),G=ratio(d,ch),
                exact=ratio(m,ch),reverse=ratio(v,ch),gap=ratio(m.astype(int)-v,ch),
                precision=ratio(m,p[:,0]!=p[:,1]))


def response():
    seeds = (1769020,1769021)
    x = np.concatenate([resample(32768,s)[0] for s in seeds],axis=1)
    print('conditional same-top-three test, independent Gaussian pairs PCG64',seeds,'n',x.shape[1])
    v = x.reshape(-1,10)
    ans = x.argsort(2)[:,:,-2]
    assert np.array_equal(*ans)
    ps = {k:np.stack([predict('main',m,END,k,v).argmax(1).reshape(ans.shape)
                      for m in ARCHIVE]) for k in KEYS}
    ps['donor'] = np.broadcast_to(predict('main','s0',END,'P',v).argmax(1).reshape(ans.shape),ps['P'].shape)
    y = np.stack([choices(weights(m),v).reshape(ans.shape) for m in ARCHIVE])
    print('teacher changes',ratio(y[:,0]!=y[:,1]).show())
    r = {}
    for k,p in ps.items():
        r[k] = signs(y,p)
        for key,value in r[k].items():
            print('orientation CI',k,key,value.show())
    for k in ('T','S','Wide','donor'):
        for key in ('G','gap','precision'):
            print('orientation CI',k+'-P',key,(r[k][key]-r['P'][key]).show())


def check():
    rng = np.random.default_rng(1779978)
    x = rng.normal(size=(2048,10))
    y = x.argsort(1)[:, -2]
    v = pin(x)
    z = rng.normal(size=v.shape)
    a = rng.integers(10,size=2048)
    shift = maximum(z,v,a)
    ref = np.mean((z+shift*v).argmax(1)==a)
    assert all(np.mean((z+t*v).argmax(1)==a)<=ref for t in np.linspace(-10,10,257))
    same_mass(z,v,y,257)
    p = a.reshape(1,2,-1)
    assert signs(p,p)['G'].v==1 and signs(p,p[:,::-1])['G'].v==-1
    print('interval, coverage and orientation gates passed')


if __name__=='__main__':
    start = process_time()
    header()
    dict(dev=check,calibrate=calibrate,response=response)[sys.argv[1]]()
    print('challengeCPU',round(process_time()-start,3))
