"""Recompute endpoint interventions with stock recurrent layers and explicit true labels."""
import sys
import numpy as np
import torch as th
from az import zoo
from independent import stock,alternate
from spec import ROOT,TEST,load,unpack
from time import process_time

th.set_num_threads(1)


@th.no_grad()
def shifted(flat,x,t,e):
    net=zoo.initialize(2321912).double()
    th.nn.utils.vector_to_parameters(th.tensor(flat,dtype=th.float64),net.parameters())
    r,o=net
    p=th.tensor(x,dtype=th.float64)
    top,keys=th.topk(p,2,dim=1)
    keep=(top[:,0]>0)&(keys[:,0]<5)
    p,top,k=p[keep],top[keep],keys[keep,0]
    before,suffix=p[:,:t-1],p[:,t-1:]
    m=top[:,0]
    g=.5*(m-top[:,1].clamp_min(0))
    def insert(x):return th.cat((before,x[:,None],suffix),1)
    seq=th.stack([insert(m-g),insert(m),insert(m+g)])
    full=seq.flatten(0,1)
    labels=th.topk(seq[[0,2]],2,dim=2).indices[:,:,1]
    assert (labels[0]==t-1).all() and (labels[1]==k).all()
    states,h=r(full[:,:,None])
    out=o(h[0]).reshape(3,-1,10)
    current=states[:,t-1].reshape(3,-1,16)
    def intervention(only):
        a=current[[0,2]]
        b=current[1].expand_as(a)
        policy=th.arange(16)==e
        repl=th.where(policy if only else ~policy,a,b)
        if suffix.shape[1]:
            _,s=r(suffix.repeat(2,1)[:,:,None],repl.reshape(1,-1,16).contiguous())
            repl=s.reshape(2,-1,16)
        return o(repl)
    def hit(q):return (q.argmax(-1)==labels).double().mean(1)
    def gain(q):
        z=q[:,th.arange(len(k)),k]-q[:,:,t-1]
        return (z[1]-z[0]).mean()
    real=out[[0,2]]
    blocked=intervention(False)
    one=intervention(True)
    loss=hit(real)-hit(blocked)
    base=hit(out[1]).mean()
    return np.array([hit(real).mean(),loss.mean(),hit(one).mean()-base,base,
                     loss[0],loss[1],gain(real),gain(real-blocked),gain(one)])


def audit(weights,seed,e):
    w,p=alternate(weights,[seed,31])
    j=int(np.flatnonzero(p==e)[0])
    x=np.random.default_rng([seed,0]).normal(size=(4096,9))
    return np.stack([shifted(w,x,t,j) for t in (6,8,9,10)])


def pilot():
    from delay import sample,move
    d=load(ROOT/'main_end.npz')
    for i in (2,8):
        flat=d['w'][i,0]
        p=sample([2321920+i,0],4096)
        ref=move(unpack(flat),p,5)[:,[0,1,3,4,5,6,8,9,10]]
        q=audit(flat,2321920+i,5)
        print('delay stock vs NumPy max absolute at 65536',np.max(abs(ref-q)))
        np.testing.assert_allclose(ref,q,rtol=1.e-11,atol=1.e-11)


def terminal():
    d=load(ROOT/'late_end.npz')
    q=load(ROOT/'late_obs.npz')
    r=load(ROOT/'delay_obs.npz')
    cols=[list(q['keys']).index(k) for k in ('gate','threshold','positive')]
    cs=[list(r['fields']).index(k) for k in ('hit','loss','restore','mid','below','above','total','via','alone')]
    errors=[]
    for i in (0,13,29,40,60,63,71,87,105,116,127,len(q['metrics'])-1):
        x=np.random.default_rng([TEST+i,5]).normal(size=(16384,10))
        truth=np.argpartition(-x,1,axis=1)[:,1]
        for j,a in enumerate(d['arms']):
            flat=d['w'][i,j,-1]
            z,gate=stock(flat,x)
            np.testing.assert_allclose(gate,q['metrics'][i,-1,j,cols],rtol=1.e-11,atol=1.e-12)
            np.testing.assert_equal((z.argmax(1)==truth).mean(),q['metrics'][i,-1,j,0])
            if a not in ('D','C'):continue
            k=list(r['arms']).index(a)
            moved=audit(flat,2337600+i,int(gate[0]))
            ref=r['data'][i,-1,k][:,cs]
            errors.append(np.max(abs(moved-ref),0))
            np.testing.assert_allclose(moved,ref,rtol=1e-10,atol=1e-10)
    print('48 terminal accuracy, E sign/index and threshold checks passed')
    print('24 terminal stock rescaled/permuted, four positions each. max error hit loss restore mid below above total via alone',
          np.max(errors,0),'CPU',process_time())


def outcomes():
    for kind in ('corr','partner'):
        q=load(ROOT/(kind+'_obs.npz'))
        checked=0
        if kind=='corr':
            for i in [0,3,16,49,72,len(q['metrics'])-1]:
                x=np.random.default_rng([TEST+i,8]).normal(size=(4096,10))
                y=np.argpartition(-x,1,axis=1)[:,1]
                for j,w in enumerate(q['end'][i]):
                    z,e=stock(w,x)
                    np.testing.assert_equal((z.argmax(1)==y).mean(),q['metrics'][i,j,-1,0])
                    np.testing.assert_equal(e[0],q['metrics'][i,j,-1,list(q['keys']).index('gate')])
                    checked+=1
        else:
            f=load(ROOT/'partner_pred.npz')
            for i in [0,2,7,31,58,len(f['slot'])-1]:
                for h in range(3):
                    x=np.random.default_rng([2339940,i,h+1]).normal(size=(8192,10))
                    y=np.argpartition(-x,1,axis=1)[:,1]
                    slot=f['slot'][i]
                    for k,col in enumerate(('low','high')):
                        idx=f[col][i]
                        for j in range(4):
                            z,_=stock(q['w'][h,i,k,j],x)
                            choice=z.argmax(1)==slot
                            vals=[choice.mean(),choice[y==slot].mean()]
                            np.testing.assert_array_equal(vals,q['data'][h,i,idx,j,:,slot])
                            checked+=1
        print(kind,'independent stock checks',checked,'CPU',process_time())


def release(full=False):
    # Rebuild every top-three count directly from saved weights and stock layers.
    for weights,obs,offset in [('release_fresh','release_holdout',192),('release_w','release_obs',0)]:
        src,ref=[load(ROOT/(key+'.npz')) for key in (weights,obs)]
        for key in ('steps','arms'):np.testing.assert_array_equal(src[key],ref[key])
        n=len(src['w'])
        ids=range(n) if full else [0,n//2,n-1]
        checked=0
        for i in ids:
            x=np.random.default_rng([TEST+offset+i,14]).normal(size=(4096,10))
            ranks=th.topk(th.as_tensor(x),3,dim=1).indices[:,[1,0,2]].numpy()
            for w,counts in zip(src['w'][i].reshape(-1,432),ref['data'][i,...,:3].reshape(-1,3),strict=True):
                z,_=stock(w,x)
                np.testing.assert_array_equal(np.sum(z.argmax(1)[:,None]==ranks,axis=0),4096*counts)
                checked+=1
        print(weights,'independent accuracy and first/third error counts exact',checked,'CPU',process_time())


if __name__=='__main__':
    dict(pilot=pilot,terminal=terminal,outcomes=outcomes,release=release,all=lambda:release(True))[sys.argv[1]]()
