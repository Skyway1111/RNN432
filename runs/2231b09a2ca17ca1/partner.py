"""Can changing other slots reverse an intervention at fixed own assignment?"""
from spec import *
from time import monotonic,process_time
import sys

SEED=2323000
CANDIDATES=8
FORECAST=('P','Q','rP','rQ','lP','lQ')
PAIR=('DP','DQ','P','Q','PD','QD','DPo','DQo')
TRIALS=3
FROZEN=ROOT/'partner_pred.npz'


def groups(i):
    parts=[m for m in range(1,1024,2) if m.bit_count()==5]
    assert len(parts)==126
    return np.random.default_rng([2339900,i]).choice(parts,size=CANDIDATES,replace=False).astype(np.int32)


def pilot():
    from birth import Forecast,init,resources,METHODS
    from train import Chain
    tr=Forecast(8,DEV+1200,4,4,FORECAST,(512,))
    starts=init(DEV+500,8)
    color=masks(DEV+787,48)[:8]
    pred=tr.predict(starts[:,0],color)
    full=Forecast(8,DEV+1200,4,4,steps=(512,))
    expected=full.predict(starts[:,0],color)[:,[METHODS.index(k) for k in FORECAST],0]
    np.testing.assert_array_equal(pred[:,:,0],expected)
    begin=monotonic()
    for _ in range(5):tr.predict(starts[:,0],color)
    print('GPU prediction seconds projected 128 by 8',round((monotonic()-begin)*128/5,3))
    # Complement the two arms by relabeling the colors and reversing the independent fair coin.
    tr=Chain(8,PAIR)
    tr.start(starts,0,DEV+909,color)
    tr.inputs()
    before=tr.x.clone()
    tr.mask.bitwise_xor_(1023)
    tr.coin.copy_((tr.coin+.125)%1.)
    tr.mates(grid=(32,8,1),block=(256,1,1),args=[tr.x,tr.coin,tr.mode,tr.k,tr.raw,tr.mask])
    for a,b in ('PQ','QP'):
        np.testing.assert_array_equal(before[:,tr.draws.index(a)].cpu().numpy(),tr.x[:,tr.draws.index(b)].cpu().numpy())
    tr.start(starts,0,DEV+909,color)
    q=tr.frames([512])
    rev=Chain(8,PAIR[::-1])
    rev.start(starts,0,DEV+909,color)
    np.testing.assert_array_equal(rev.frames([512])['state'][:,::-1],q['state'])
    print('subset of full forecast, complemented mates and reverse-order 512 exact')
    resources()


def forecast(n):
    from birth import Forecast,init,resources
    t=monotonic()
    tr=Forecast(CANDIDATES,2339700,4,4,FORECAST,(512,))
    parts=np.stack([groups(i) for i in range(n)])
    starts=init(SEED,n)[:,0]
    out=[]
    for i,w in enumerate(starts):
        out.append(tr.predict(np.tile(w,(CANDIDATES,1)),parts[i])[:,:,0])
        if (i+1)%32==0:print('partner forecast',i+1,'seconds',round(monotonic()-t,3))
    assert np.isfinite(out).all()
    put(ROOT/'partner_w.npz',arms=np.array(FORECAST),mask=parts,w=np.stack(out))
    resources()


def train():
    from train import init,resources,Chain
    q=load(FROZEN)
    parts=q['mask']
    n=len(parts)
    starts=init(SEED,n)
    tr=Chain(n,PAIR)
    t=monotonic()
    out,proof=[],[]
    for r in range(TRIALS):
        row=[]
        ref=None
        for h in range(CANDIDATES):
            tr.start(starts,0,2339930+r,parts[:,h])
            s=tr.frames([512])
            draw=s['x'][:,0]
            if ref is not None:np.testing.assert_array_equal(draw,ref)
            else:ref=draw
            row.append(s['w'][:,:,0])
        out.append(np.stack(row,1))
        proof.append(ref)
        print('partner paired training',r,'seconds',round(monotonic()-t,3))
    assert np.isfinite(out).all()
    put(CACHE/'partner_post.npz',arms=PAIR,w=np.stack(out),mask=parts,x=np.stack(proof))
    resources()


def classify(w,x,y,count):
    a,r,o=unpack(w)
    h=np.zeros((len(y),16))
    for v in x.T:h=(v[:,None]*a+h@r.T).clip(0)
    c=(h@o.T).argmax(1)
    return np.stack((np.bincount(c,minlength=10)/len(y),np.bincount(c[c==y],minlength=10)/count))


def score(w,r):
    out=[]
    for i,m in enumerate(w):
        x=np.random.default_rng([2339940,i,r]).normal(size=(8192,10))
        y=x.argsort(1)[:,-2]
        ct=np.bincount(y,minlength=10)
        arr=[classify(z,x,y,ct) for z in m.reshape(-1,432)]
        out.append(np.stack(arr).reshape(m.shape[:-1]+(2,10)))
        if (i+1)%32==0:print('partner scores',r,i+1,'CPU',round(process_time(),2))
    return np.stack(out)


def choose():
    f=load(ROOT/'partner_w.npz')
    v=score(f['w'],0)
    y=colors(f['mask'])*(v[:,:,0,0]-v[:,:,1,0])
    slot=np.ptp(y,1).argmax(1)
    a=y[np.arange(len(y)),:,slot]
    lo=a.argmin(1)
    hi=a.argmax(1)
    put(FROZEN,mask=f['mask'],data=v,slot=slot,low=lo,high=hi,arms=f['arms'])


def observe():
    z=load(CACHE/'partner_post.npz')
    f=load(FROZEN)
    np.testing.assert_array_equal(z['mask'],f['mask'])
    v=np.stack([score(x,r+1) for r,x in enumerate(z['w'])])
    assert np.isfinite(v).all()
    sel=np.stack([f['low'],f['high']],1)
    keep=z['w'][:,np.arange(len(sel))[:,None],sel]
    put(ROOT/'partner_obs.npz',arms=z['arms'],data=v,w=keep,x=z['x'],mask=z['mask'])


def audit():
    from target import targets
    dev=load(CACHE/'color48.npz')
    s=dev['w'][:2,:8,2]
    before=process_time()
    v=score(s,7)
    print('CPU time for 16 models',process_time()-before)
    for i,w in enumerate(s):
        x=np.random.default_rng([2339940,i,7]).normal(size=(8192,10))
        for k,flat in enumerate(w):
            q=targets(unpack(flat),x)
            q[0]/=10
            np.testing.assert_array_equal(q[:2],v[i,k])
    print('choice and conditional accuracy exact on development starts')
    for i in range(128):
        for mask in groups(i):
            c=colors(mask)
            for col in c:
                s=col*c
                assert (np.sum(s>0)-1+.5*np.sum(s<0))/9==13/18
    print('13/18 vs 5/18 guaranteed under all 1024 partitions per slot')


if __name__=='__main__':
    dict(pilot=pilot,forecast=forecast,train=train,select=choose,observe=observe,audit=audit)[sys.argv[1]](*map(int,sys.argv[2:]))
