"""Independent vectorized scalar-segment test and knot maxima using all rival logits."""
import sys
from time import process_time
import numpy as np
from data import HERE,ROOT,Network,draw,models
from run import SPECS


def test(net,z,labels,r,stats,detail):
    idx = np.arange(len(z))
    c = net.O[labels[:,0]]-net.O[labels[:,1]]
    d = np.sign(net.a)*r
    cut = np.divide(-z,d[:,None],out=np.zeros_like(z),where=d[:,None]!=0)
    plan = np.sort(np.c_[-np.ones(len(z)),np.clip(cut.reshape(len(z),-1),-1.,1.),np.ones(len(z))])
    out = net.live(z[:,None]+plan[:,:,None,None]*d[:,None,None])
    target = np.broadcast_to(labels[:,None,:,None],(*out.shape[:-1],1))
    margin = np.take_along_axis(out,target,-1)-out
    np.put_along_axis(margin,target,1.,axis=-1)
    m = margin.reshape(*out.shape[:2],-1)
    a = m[:,:-1]
    slope = np.diff(m,axis=1)
    root = np.divide(-a,slope,out=np.zeros_like(a),where=slope!=0)
    low = np.where(slope>0,root,0.).max(-1)
    high = np.where(slope<0,root,1.).min(-1)
    valid = ((slope!=0)|(a>0)).all(-1)&(low<high)&(np.diff(plan,axis=1)>0)
    np.testing.assert_array_equal(valid.any(1),stats[:,9])
    def maxd(s):
        h = np.maximum(0.,z[:,None]+s[:,:,None,:])
        raw = (h[:,:,0]-h[:,:,1]-h[:,:,2]+h[:,:,3])*c[:,None]/4
        return raw.max(1).sum(1)
    ks = np.concatenate([-r[:,None],np.clip(-z,-r[:,None],r[:,None]),r[:,None]],axis=1)
    constrained,free = maxd(ks),maxd(-z)
    np.testing.assert_allclose(constrained,detail[:,3],atol=1.e-9,rtol=1.e-11)
    np.testing.assert_allclose(free,detail[:,4],atol=1.e-9,rtol=1.e-11)
    base = net.live(z)
    old = base[idx[:,None],np.arange(4),labels]
    other = base[idx[:,None],np.arange(4),labels[:,[1,0,3,2]]]
    base[idx[:,None],np.arange(4),labels] = -np.inf
    base[idx[:,None],np.arange(4),labels[:,[1,0,3,2]]] = -np.inf
    outside = base.max(-1)
    D = (old-other).mean(1)
    for k,goal in enumerate([constrained,free]):
        add = (goal-D)[:,None]
        actual = ((old+add/2>other-add/2)&(old+add/2>outside)).all(1)
        np.testing.assert_array_equal(actual,stats[:,6+k])


def run(mode,ws):
    start = process_time()
    with np.load(HERE/(mode+'.npz')) as data:
        a,b,box = data['stats'],data['details'],data['box']
    for i,w in enumerate(ws):
        q = draw(ROOT+i+(4000 if mode=='repeat' else 0),64)
        for j,(age,spec,name) in enumerate(SPECS[mode]):
            net = Network(w[age])
            z,delta = net.prepare(q)
            r = delta*spec/8 if spec else np.broadcast_to(box[i],delta.shape)
            test(net,z,q[2],r,a[i,:,j],b[i,:,j])
    print(mode,'shared scalar, bounded/free D and explicit score tests passed',
          64*len(ws)*len(SPECS[mode]),'CPU',round(process_time()-start,3))


if __name__ == '__main__':
    _,ws = models()
    for mode in ('main','repeat'):
        run(mode,ws[:2] if 'quick' in sys.argv else ws)
