"""Replay fixed rows and deliberately sampled disagreements from the raw archives."""
from archive import *
from checks import gradient,joint_laws,local_probe
from forecast import predict,wedge_grad
import duration
import events
import gauge


def gradient_check(meta):
    errors=[]
    for i in range(12):
        k,p=meta['k'][i],meta['p'][i]
        w=meta['duo'][i,0,0]
        source=rng(meta['seed'][i],98)
        r=p*source.rayleigh(size=256)
        t=source.uniform(15*np.pi/64,17*np.pi/64,len(r))
        x,y=r*np.cos(t),r*np.sin(t)
        a=wedge_grad(w,k,p,x,y)
        g=gradient(w[None],np.stack([x,y],1)[:,:,None])[:,0]*B
        ref=g[:,[2+3*k,1-k,3+k]]*[1,p,1]
        errors.append(abs(a-ref).max(0))
    assert np.max(errors)<1e-10
    print('3072 independent one-example forecast checks max K,A,C discrepancy',np.max(errors,axis=0))


def verify_prefix():
    z=load('prefix')
    seeds=np.arange(1740000,1760000)
    start=np.stack([tiny.initial(int(s)) for s in seeds])
    d=design(start)[0]
    ix=np.flatnonzero(d[:,0]!=d[:,1])
    ids=ix[:len(z['seed'])]
    np.testing.assert_array_equal(z['seed'],seeds[ids])
    np.testing.assert_array_equal(z['start'],start[ids])
    np.testing.assert_array_equal(z['signs'],d[ids])
    for key,val in stack([forecast(s) for s in z['duo'][:,0]]).items():
        np.testing.assert_array_equal(z[key],val)
    print('initializations, flagged, screened, counts tie,sensitive,low,high,bilateral',
          len(seeds),len(ix),len(ids),np.bincount(z['group']+1))
    print('prefix hash',digest(*z.values()))
    f=load('predictions')
    meta=select(cohort(z,'main'),slice(len(f['seed'])))
    np.testing.assert_array_equal(meta['seed'],f['seed'])
    print('forecast rows',len(f['seed']),'prefix subset hash',digest(*meta.values()))
    for i in (0,1,len(meta['seed'])-1):
        new=predict(select(meta,i),2048)
        for key,x in new.items():
            np.testing.assert_array_equal(x,f[key][i])
    print('three held-out predictions reproduced exactly')
    gradient_check(meta)
    return z


def fit_check(meta,i):
    seed=meta['seed'][i]
    duo=prefix(seed,meta['start'][i])
    np.testing.assert_array_equal(duo,meta['duo'][i])
    return duo[0]


def replay(z,kind):
    raw=load(kind)
    n=len(raw['seed'])
    meta=cohort(z,kind)
    names=arms_for(kind)
    np.testing.assert_array_equal(raw['seed'],meta['seed'][:n])
    rows={0,n-1}
    swap=kind=='main'
    target=names
    if swap:
        rows.update([1,2,n//2])
        target=['N','R','S','T','I','IA','IC','IAC','Hi','Lo','Coin','M3','M2']
        hit=sides(raw['late'][:,-1])
        for a,b in [('N','S'),('T','IAC'),('IA','IC'),('Hi','Lo')]:
            changed=np.flatnonzero(hit[:,names.index(a)]!=hit[:,names.index(b)])
            if len(changed):
                rows.add(int(changed[0]))
        print('replay fixed plus first disagreements N/S, T/IAC, IA/IC, Hi/Lo, when present')
    for i in sorted(rows):
        seed=meta['seed'][i]
        state=fit_check(meta,i) if swap else meta['duo'][i,int(kind=='ordinary')]
        result=trial(seed,state,target,kind=='alt',swap)
        for key,arr in result.items():
            if key=='seed':
                continue
            ix=[names.index(a) for a in target]
            if key=='late' and swap:
                ix+=list(range(len(names),len(names)+len(SWAPS)))
            axis=1 if key in ('snaps','late') else 0
            np.testing.assert_array_equal(arr,np.take(raw[key][i],ix,axis=axis))
        print(kind,i,seed,'bitwise',len(target),'arms +',len(SWAPS) if swap else 0,'transfers',flush=True)
    if swap:
        errors=[]
        h=warm(meta['seed'][0],meta['duo'][0,0],NAMES,
               probe=local_probe(meta['k'][0],meta['p'][0],errors))
        np.testing.assert_array_equal(h['warm'],raw['warm'][0])
        print('full CE independent local checks',len(errors)*len(NAMES),'max W,m,v errors',np.max(errors,axis=0))
        if (HERE/'gauge.npz').exists():
            q=load('gauge')
            i=np.flatnonzero(raw['seed']==q['seed'][0])[0]
            h=gauge.run_one(q['seed'][0],raw['warm'][i,[gauge.N,gauge.S]],meta['k'][i])
            for key,x in h.items():
                np.testing.assert_array_equal(q[key][0],x)
            print('gauge replay',q['seed'][0],'bitwise')
        if (HERE/'event.npz').exists():
            q=load('event')
            h=events.run_one(q['seed'][0],meta['duo'][0,0],True)
            np.testing.assert_array_equal(h['late'][:,-1],raw['late'][0,:,events.COIN])
            np.testing.assert_array_equal(h['late'][:,:-1],q['late'][0])
            np.testing.assert_array_equal(h['warm'][:-1],q['warm'][0])
            print('event + Coin replay',q['seed'][0],'bitwise, max W,m,v errors',h['error'])
        if (HERE/'follow.npz').exists():
            q=load('follow')
            ix=[NAMES.index(name) for name in duration.FOLLOW]
            h=duration.one(q['seed'][0],raw['warm'][0,ix],raw['late'][0][:,ix])
            np.testing.assert_array_equal(h['w'],q['w'][0])
            print('65536 follow replay',q['seed'][0],'bitwise')


if __name__=='__main__':
    joint_laws()
    events.check_laws()
    z=verify_prefix()
    build()
    for kind in KINDS:
        if (HERE/(kind+'.npz')).exists():
            replay(z,kind)
