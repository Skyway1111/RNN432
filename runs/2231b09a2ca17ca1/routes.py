"""How can selectively pairing a position make it less likely to be chosen?"""
from math import comb
from time import process_time
from cohort import *
from paired import Table,signs

FACTORS=('hidden','norm','direction','rivals')


def rivals(z):
    i=np.arange(len(z))
    best=z.argmax(1)
    alt=z.copy()
    alt[i,best]=-np.inf
    second=alt.argmax(1)
    other=np.broadcast_to(best[:,None],z.shape).copy()
    other[i,best]=second
    return other,np.take_along_axis(z,other,1)


def break_down(source,x):
    ws=[unpack(w) for w in source]
    h=[field.states(w,x)[0][-1] for w in ws]
    o=np.stack([w.Wo-w.Wo.mean(0) for w in ws])
    norm=np.linalg.norm(o,axis=2)

    y=(-x).argsort(1)[:,1]
    cnt=np.bincount(y,minlength=10)
    k=np.arange(10)
    i=np.arange(len(y))
    # Each column is a different counterfactual learner changing only its own row.
    vals=np.empty((16,2,10))
    for j,b in enumerate(h):
        z=b@np.concatenate(o).T
        z=z.reshape(len(x),2,10)
        rivals0=[rivals(q) for q in z.transpose(1,0,2)]
        for u in (0,1):
            for v in (0,1):
                own=z[:,v] if u==v else z[:,v]*(norm[u]/norm[v])
                for t,(ix,alt) in enumerate(rivals0):
                    win=(own>alt)|((own==alt)&(k<ix))
                    at=j+2*u+4*v+8*t
                    vals[at,0]=win.mean(0)
                    vals[at,1]=np.bincount(y,win[i,y].astype(float),minlength=10)/cnt
        raw=(b@ws[j].Wo.T).argmax(1)
        np.testing.assert_array_equal(vals[15*j,0],np.bincount(raw,minlength=10)/len(raw))
    effect=[]
    for i in range(4):
        bit=1<<i
        a=sum((vals[b|bit]-vals[b])/(4*comb(3,b.bit_count())) for b in range(16) if not b&bit)
        effect.append(a)
    effect=np.stack(effect)
    np.testing.assert_allclose(effect.sum(0),vals[15]-vals[0],atol=1.e-14,rtol=0)
    return effect


def acquire(dev):
    f=load(ROOT/'birth.npz')
    z=load(ROOT/'select_early.npz')
    actual=z['w'][:,[SELECT.index(s) for s in ('DQ','DP')],0]
    predicted=f['w'][:,[list(f['methods']).index(s) for s in ('Q','P')],0]
    out=[]
    for i,p in enumerate(zip(actual,predicted)):
        if dev and i==4:break
        q=[]
        for j,w in enumerate(p):
            x=np.random.default_rng([(DEV+1680 if dev else 2338600)+i,10+j]).normal(size=(16384,10))
            q.append(break_down(w,x))
        out.append(q)
        if (i+1)%64==0 or dev:print('decomposed',i+1,'CPU',process_time())
    if not dev:put(ROOT/'routes.npz',contributions=np.stack(out),factors=np.array(FACTORS),mask=f['mask'])


def report():
    r=load(ROOT/'routes.npz')
    m=colors(r['mask'])
    b=load(ROOT/'expected.npz')
    s=load(ROOT/'select_res.npz')
    def lift(z,pair):
        a,c=[list(z['arms']).index(j) for j in pair]
        x=(z['data'][:,0,a,:2]-z['data'][:,0,c,:2])*m[:,None]
        x[:,0]*=.1
        return x
    full=lift(b,'PQ')
    targets=[lift(s,p) for p in (('DPo','DQo'),('DPh','DQh'))]
    z=r['contributions']*m[:,None,None,None,:]
    t=Table(len(z),BOOT+5)
    print('P4 slot hybridization in probability units. Mean over 24 orders')
    for j,name in enumerate(('choice','conditional hit')):
        a,p=z[:,:,:,j].transpose(1,0,2,3)
        forecast=full[:,j]
        for label,keep in [('all',np.ones_like(forecast,bool)),('predicted decrease',forecast<0),
                           ('predicted increase',forecast>0)]:
            print(name,label,'slots',keep.sum())
            t.ratio('total',a.sum(1)*keep,keep)
            for l,k in enumerate(FACTORS):
                t.ratio('via '+k,a[:,l]*keep,keep)
                t.ratio(k+' sign from forecast',signs(a[:,l],p[:,l])*keep,keep)
            for who,v in zip(('O only','hidden only'),targets):
                t.ratio('training '+who,v[:,j]*keep,keep)
            t.ratio('norm pushes up',((a[:,1]>0)&keep),keep)
            t.ratio('direct own row pushes up',(((a[:,1]+a[:,2])>0)&keep),keep)
            t.report()
        i,k=np.unravel_index(forecast.argmin(),forecast.shape)
        print(name,'strongest forecast decrease seed,slot,assignment',i+INIT,k+1,m[i,k])
        print('frozen, fresh forecast, fresh measured',forecast[i,k],p[i,:,k].sum(),a[i,:,k].sum())
        print('terms forecast, measured',*FACTORS,p[i,:,k],a[i,:,k])


if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:acquire(sys.argv[1]=='dev')
