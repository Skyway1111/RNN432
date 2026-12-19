"""Recount held choices and E directly in the stock RNN. Check positive unit changes."""
from cohort import *
from az import zoo
import torch as th

th.set_num_threads(1)


@th.no_grad()
def stock(flat,x):
    net=zoo.initialize(DEV).double()
    th.nn.utils.vector_to_parameters(th.as_tensor(flat,dtype=th.float64),net.parameters())
    states,last=net[0](th.as_tensor(x)[:,:,None])
    logits=net[1](last[0])
    leader=th.as_tensor(x)[:,:9].amax(1).clamp_min(0)
    gate=net[0].weight_ih_l0[:,0]
    threshold=-th.nn.functional.linear(states[:,-2],net[0].weight_hh_l0)/gate
    rms=(threshold-leader[:,None]).square().mean(0).sqrt()
    k=rms.argmin()
    return logits.numpy(),np.array([k,rms[k],gate[k]>0],float)


def alternate(flat,seed):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(16)
    scale=np.exp2(rng.integers(-5,6,size=16))
    a,r,o=unpack(flat)
    w=(a[perm]*scale,r[perm][:,perm]*scale[:,None]/scale,o[:,perm]/scale)
    return np.concatenate([p.ravel() for p in w]),perm


def main():
    main_end=load(ROOT/'main_end.npz')
    obs=load(ROOT/'main_res.npz')
    keys=list(obs['keys'])
    tested=0
    diff=[]
    for i in [0,1,2,3,4,13,31,63,127,160,400,511]:
        x=np.random.default_rng([TEST+i,0]).normal(size=(4096,10))
        y=(-x).argsort(1)[:,1]
        for arm in ('N','D','C','D/C','L','DC','CD'):
            j=MAIN.index(arm)
            flat=main_end['w'][i,j]
            z,v=stock(flat,x)
            r=obs['data'][i,-1,j]
            np.testing.assert_allclose(v,r[[keys.index(k) for k in ('gate','threshold','positive')]],rtol=1.e-11,atol=1.e-13)
            np.testing.assert_equal((z.argmax(1)==y).mean(),r[keys.index('hit')])
            w,p=alternate(flat,[2337000+i,j])
            u,q=stock(w,x)
            q[0]=p[int(q[0])]
            np.testing.assert_allclose(v,q,atol=1.e-12)
            np.testing.assert_array_equal(z.argmax(1),u.argmax(1))
            diff.append(np.max(abs(u-z)))
            tested+=1
    print('stock RNN and rescaling/permutation vs held hits E sign/site, exact',tested,
          'maximum absolute logit movement',max(diff))
    sel=load(ROOT/'select_early.npz')
    so=load(ROOT/'select_res.npz')
    tested=0
    for i in [0,3,9,120,263,511]:
        x=np.random.default_rng([TEST+i,1]).normal(size=(16384,10))
        y=th.topk(th.tensor(x),2).indices[:,1].numpy()
        for name in ('P','Q','DP','DQ','D/DP','D/DQ','DPh','DPo'):
            j=SELECT.index(name)
            z,v=stock(sel['w'][i,j,0],x)
            c=z.argmax(1)
            for a in range(10):
                np.testing.assert_equal((c==a).mean()*10,so['data'][i,0,j,0,a])
                np.testing.assert_equal((c[y==a]==a).mean(),so['data'][i,0,j,1,a])
                tested+=1
    print('stock RNN choices and within-label hits, exact',tested)
    for kind in ('main','select'):
        d=load(ROOT/(kind+'_end.npz'))
        h=d['stats']
        for j,a in enumerate(d['arms']):
            if '/' not in a:continue
            k=list(d['arms']).index(a.split('/')[1])
            np.testing.assert_allclose(h[:,j,:,:2],h[:,k,:,:2],rtol=1.e-5,atol=1.e-6)
    print('all cumulative length and power donor matches within 1e−5 relative and 1e−6 absolute')


if __name__=='__main__':main()
