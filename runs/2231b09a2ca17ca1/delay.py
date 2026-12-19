"""Hold the competing values and their order fixed, move a single crossing in time."""
from spec import *
from time import process_time
import sys

TIMES=(6,8,9,10)
FIELDS=('hit','loss','specific','restore','mid','below','above','shift','total','via','alone','rms','best','dispersion','margin_sham')


def sample(seed,n):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,9))
    k=x.argmax(1)
    ok=(k<min(TIMES)-1)&(x.max(1)>0)
    x,k=x[ok],k[ok]
    s,m=np.sort(x,1)[:,[-2,-1]].T
    return x,k,m,(m-s.clip(0))*.5,rng.integers(1,10)


def move(w,p,e):
    a,r,o=w
    x,k,m,gap,roll=p
    n=len(m)
    ii=np.arange(n)
    out=[]
    h=np.zeros((n,16))
    for t in range(1,11):
        if t in TIMES:
            z=h@r.T+m[:,None]*a
            rms=np.sqrt((z*z).mean(0))/abs(a)
            mid=z.clip(0)
            diff=gap[:,None]*a
            full=np.stack([(z-diff).clip(0),(z+diff).clip(0)])
            frozen=full.copy()
            frozen[:,:,e]=mid[:,e]
            alone=np.broadcast_to(mid,full.shape).copy()
            alone[:,:,e]=full[:,:,e]
            # All seven states share each suffix token. There are two sides per intervention.
            u=np.concatenate((full,frozen,alone,mid[None]))
            for val in x[:,t-1:].T:
                u=(u@r.T+val[:,None]*a).clip(0)
            logits=u@o.T
            truth=np.stack([np.full(n,t-1),k])
            def acc(v):return (v.argmax(-1)==truth).mean(1)
            def swing(v):
                margin=v[:,ii,k]-v[:,:,t-1]
                return (margin[1]-margin[0]).mean()
            raw=logits[:2]
            clamped=logits[2:4]
            saved=logits[4:6]
            dose=raw-clamped
            shuffle=raw-np.roll(dose,roll,axis=2)
            hit=acc(raw)
            loss=hit-acc(clamped)
            midscore=acc(logits[6:]).mean()
            out.append([hit.mean(),loss.mean(),(acc(shuffle)-acc(clamped)).mean(),acc(saved).mean()-midscore,midscore,
                        *loss,hit.mean()-acc(shuffle).mean(),swing(raw),swing(dose),swing(saved),rms[e],
                        float(rms.argmin()==e),dose.std(2).mean(),swing(raw-shuffle)])
        if t<10:h=(h@r.T+x[:,t-1,None]*a).clip(0)
    return np.stack(out)


def pilot():
    from crossover import score
    z=load(CACHE/'dev32_65536.npz')
    ids=[list(z['arms']).index(k) for k in 'NCD']
    out=[]
    sign=[]
    for i,ws in enumerate(z['w'][:,ids,-1]):
        x=np.random.default_rng([DEV+1901,i]).normal(size=(2048,10))
        p=sample([DEV+1902,i],2048)
        for v in ws:
            w=unpack(v)
            e=int(score(w,x)[9])
            out.append(move(w,p,e))
            sign.append(int(w[0][e]>0))
    z=np.stack(out)
    print('columns',*FIELDS)
    for s in [0,1]:
        sel=np.array(sign)==s
        print('polarity',s,sel.sum())
        for t,x in zip(TIMES,z[sel].mean(0)):print(t,x.round(5))
    print('CPU',process_time())


if __name__=='__main__' and sys.argv[1]=='pilot':pilot()
