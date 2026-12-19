"""Trial on new starts with forecasts sealed before rejoining both training paths."""
from designer import *
from hashlib import sha256
DIR=HERE/'test'
DIR.mkdir(exist_ok=True)
STARTS=range(3340000,3340160)
CROSS=[32768,131072,139264,196608,FORK]
POST=[FORK+2048,393216,524288,786432,TOTAL]
def save(path,**data):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data);tmp.replace(path)
def march(s,r,groups,lr,age,stops):
    sim=kernel(BASE/'long.cpp','step',(INT,INT,INT,F64,F64,F64,F64,I32,F64),*o.FLAGS)
    rng=np.random.default_rng([s,r])
    q=groups.copy(order='C')
    n=len(q)
    path=np.empty((512*n,3,10))
    bad=np.zeros(n,np.int32)
    peak=np.zeros(n)
    t=age;result=[];rate=[]
    for stop in stops:
        err=0.
        assert stop-t>=2048
        while t<stop:
            step=min(512,stop-t)
            x=rng.standard_normal((step,2,1024))
            a=lr[t-age:t-age+step]
            sim(t,step,n,x,np.ascontiguousarray(a),q,path,bad,peak)
            assert np.isfinite(q).all() and (bad==0).all()
            if stop-t<=2048:err+=np.sum(1-o.solve(path[:step*n,0])['first'].reshape(step,n),0)/2048
            t+=step
        result.append(q.copy());rate.append(err)
    return dict(state=np.stack(result),bad=bad,peak=peak,error=np.stack(rate))
def head(s,lr,stops=CROSS):
    start=next(o.checkpoints(s,[AGE]))
    ok=o.eligible(start[0])
    data=dict(initial=start,eligible=ok,seed=s)
    if ok:data.update(march(s,1,np.stack([start,start]),lr,AGE,stops))
    return data
def check(arms):
    assert len(arms.shape)==4
    geom=geo(arms[:,:,0])
    for m in names:
        k=names.index(m)
        if m in 'NRB':continue
        for key in (['cut'] if m=='Z' else ['cut','S','l']):
            np.testing.assert_allclose(geom[key][:,0],geom[key][:,k],rtol=1e-12,atol=1e-12)
        if m in 'HLX':
            np.testing.assert_allclose(geom['f'][:,0],geom['f'][:,k],atol=1e-13)
    assert (geom['l']>0.).all()
def prepare(n,r,age=FORK,block=2048,forecastblock=1024):
    arms=make(n,r,age,block);check(arms)
    ticks=[t-age for t in POST]
    row=arms.reshape(-1,3,10)
    tmp=[]
    for k in range(0,len(row),192):
        q=row[k:k+192]
        opts=np.repeat(np.array([policy()],float),len(q),axis=0)
        est=c.forecast(q,age,opts,ticks,'full',forecastblock)
        w=est.weights(q[:,0])
        tmp.append((w,est.valid))
    p,ok=map(np.concatenate,zip(*tmp))
    return dict(arms=arms,forecast=p.reshape(len(n),len(names),len(ticks),10).transpose(0,2,1,3),valid=ok.reshape(len(n),len(names)))
def getsha():
    h=sha256()
    for s in STARTS:h.update((DIR/f'i{s}.npz').read_bytes())
    h.update((DIR/'forecast.npz').read_bytes())
    return h.hexdigest()
def main(stage,j=0,m=1):
    tic=process_time()
    if stage=='i':
        lr=rates()[:FORK-AGE,:2]
        for s in STARTS[j::m]:
            f=DIR/f'i{s}.npz'
            if f.exists():continue
            save(f,**head(s,lr))
            print('head',s,round(process_time()-tic,2),flush=True)
    if stage=='f':
        xx=[dict(np.load(DIR/f'i{s}.npz')) for s in STARTS]
        ix=np.array([v['eligible'] for v in xx])
        keys=np.array(STARTS)[ix]
        print('enrolled',len(keys),'of',len(xx),flush=True)
        pair=np.stack([v['state'][-1] for v in xx if v['eligible']])
        f=prepare(pair[:,0],pair[:,1])
        save(DIR/'forecast.npz',seeds=keys,names=names,**f)
        d=getsha()
        (DIR/'lock').write_text(d)
        print('digest',d,'invalid',(~f['valid']).sum(),round(process_time()-tic,2),flush=True)
    if stage=='o':
        assert getsha()==(DIR/'lock').read_text()
        src=dict(np.load(DIR/'forecast.npz'))
        arr=response.rates(2,FORK,TOTAL-FORK)[:,None]
        lr=np.broadcast_to(arr,(len(arr),len(names)))
        for k in range(j,len(src['seeds']),m):
            s=src['seeds'][k]
            f=DIR/f'o{s}.npz'
            if f.exists():continue
            y=march(s,2,src['arms'][k],lr,FORK,POST)
            save(f,seed=s,**y)
            print('done',k,s,round(process_time()-tic,2),flush=True)
def smoke():
    t=process_time()
    s=3330000
    p=head(s,rates()[:FORK-AGE,:2])
    a,b=load(OUT)
    w=b['state'][0,np.isin(TAPS,CROSS),:2]
    np.testing.assert_array_equal(p['state'],w)
    print('prefix exact',round(process_time()-t,2),flush=True)
    v=prepare(w[-1,:1],w[-1,1:])
    assert v['valid'].all()
    assert len(names)==12
    q=v['arms'][0]
    lr=np.broadcast_to(response.rates(2,FORK,8192)[:,None],(8192,len(q)))
    t=process_time()
    r=march(s,2,q,lr,FORK,[FORK+2048,FORK+8192])
    print('8k suffix cpu',process_time()-t,'post',r['error'].mean(0),flush=True)
    rng=np.random.default_rng([s,2])
    h=q.copy()
    for j in range(16):o.advance(FORK+j*512,h,np.zeros(len(q),int),rng.normal(size=(512,2,1024)),np.zeros(512,int))
    print('max vs native',np.max(abs(h-r['state'][-1])))
    np.testing.assert_allclose(h,r['state'][-1],rtol=1.e-8,atol=1.e-10)
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:main(sys.argv[1],*map(int,sys.argv[2:]))
