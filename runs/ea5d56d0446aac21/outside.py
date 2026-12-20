"""Assess rival accessibility on the whole real line, separately from the ten-sigma scoring interval."""
import sys,time
from study import *
from report import data,band,boot,ratio
extra=C.CDLL(str(TMP/'global.so'))
extra.auditline.argtypes=[C.c_int]*3+[C.c_void_p]*3
extra.auditline.restype=None

def collect(g,count):
    z=data(g,'live')
    f=data(g,'forecast')
    records=[]
    now=time.monotonic()
    for i in range(count):
        d,n=sz(g)
        p=Prefix(raw(g)[0][i,0].astype(float),draw(g,i,3,f['config'][3]),d)
        step=z['delta'][i]
        w,r,_,_=p.arrays([p.base,p.full(step)[0],p.linear(step),p.linear(f['steps'][i,0])])
        out=np.zeros((len(p.x),12))
        extra.auditline(d,n,len(p.x),*ptr(w,r,out))
        y=out.mean(0)
        assert out[:,0].max()<1.e-8
        assert out[:,11].max()==0
        np.testing.assert_allclose(y[[1,8]],z['metrics'][i,0,[2,12]],atol=1.e-12)
        records.append(np.r_[y,out[:,0].max()])
    print('global',g,count,round(time.monotonic()-now,2))
    save((HOME if count==128 else TMP)/f'outside{g}.npz',scores=np.stack(records))

def show(g):
    z=data(g,'outside')['scores']
    B=boot(len(z),5209930+g)
    print('global topology',g,'direct vs compactified max prefix disagreement',z[:,-1].max())
    for j,label in [(2,'absent entire real line'),(5,'nonadjacent on complete old envelope'),(8,'absent in [-10,10]')]:
        count=B@z[:,j]
        print(label,'fraction of switches',band(ratio(count,B@z[:,1])),'recall given and ex ante',
              *[band(ratio(B@z[:,j+k],count)) for k in (1,2)])

if __name__=='__main__':
    if sys.argv[1]=='report':
        for g in range(4): show(g)
    else: collect(*map(int,sys.argv[1:]))
