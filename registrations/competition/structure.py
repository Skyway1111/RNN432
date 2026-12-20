"""How much of true variation among tied-pair placements comes from relative time?"""
import hashlib,sys
import numpy as np
from scipy.special import log_ndtr
from az import panel,field,model
from trial import DIR,evaluate,GRID,UP,I
from position import design

r,R=design()
c=R[:,:10].argmax(1)
i,j=R[:,10:].nonzero()[1].reshape(-1,2).T
lookup=np.zeros((10,10,10),int)-1
lookup[c,i,j]=lookup[c,j,i]=np.arange(360)
def data():
    old=np.stack([field.pack(model.load(m)) for m in model.NAMES])
    for b,w in enumerate(np.concatenate([old,panel.terminals()[:18]])):
        dw=np.random.default_rng(5693000+b).normal(size=w.shape)
        yield w+np.array([.002,.004])[:,None]*dw

def predict(ws):
    cells=np.stack([evaluate(field.unpack(w,16,10))[0][...,3] for w in ws])
    return cells[:,r].mean(3)

def assignment(x,order):
    a,b,t=order[:,-1:-4:-1].T
    s=-log_ndtr(-x[np.arange(len(x))[:,None],order[:,-1:-4:-1]])
    up=(s[:,0]-s[:,1] < s[:,1]-s[:,2])
    return up*360+lookup[np.where(up,t,a),b,np.where(up,a,t)]

def measure(b,ws,blocks=32):
    rng=np.random.default_rng(5694000+b)
    counts=np.zeros((2,len(ws)+1,720),int)
    for half in range(2):
        for z in range(blocks):
            x=rng.normal(size=(16384,10))
            order=x.argsort(1)
            ids=assignment(x,order)
            pred,label=panel.choices(ws,x)
            assert ids.min()>=0 and ids.max()<720
            np.testing.assert_array_equal(label,order[:,-2])
            if not z:
                a,b2,t=order[:,-1:-4:-1].T
                from scipy.special import ndtr
                u=ndtr(-x[np.arange(len(x))[:,None],np.column_stack([a,b2,t])])
                hi=u[:,0]*u[:,2]>u[:,1]**2
                np.testing.assert_array_equal(hi,ids>=360)
                np.testing.assert_array_equal(np.where(hi,t,a),c[ids%360])
                np.testing.assert_array_equal(np.sort(np.stack([b2,np.where(hi,a,t)]),0),np.stack([i[ids%360],j[ids%360]]))
                for w,p in zip(ws,pred):
                    u=field.states(field.unpack(w,16,10),x[:512])[1]
                    np.testing.assert_array_equal(u.argmax(1),p[:512])
            counts[half,0]+=np.bincount(ids,minlength=720)
            for a,row in enumerate(pred):
                counts[half,1+a]+=np.bincount(ids[row==label],minlength=720)
    return counts.reshape(2,len(ws)+1,2,360)
def seal(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(job):
    path=DIR/'structure.npz'
    if job=='smoke':
        w=next(data())
        p=predict(w)
        assert p.shape==(2,2,360,4,2)
        expected=I[np.argsort(r.ravel())].reshape(2,720)//2
        assert (expected[0]<360).all()
        z=measure(42,w,1)
        assert (z[:,0].sum((-2,-1))==16384).all()
        print('smoke shape, placement, labels, torch-free FP64 checks passed')
    if job=='predict':
        ws=np.stack(list(data()))
        p=np.stack([predict(w) for w in ws])
        assert np.isfinite(p).all()
        with path.open('xb') as f:np.savez_compressed(f,p=p,w=ws)
        print(seal(path))
    if job=='measure':
        assert seal(path)==(DIR/'structure.sha').read_text().strip()
        weights=np.load(path)['w']
        for b,w in enumerate(data()):
            np.testing.assert_array_equal(w,weights[b])
            target=DIR/f'validation-{b}.npy'
            assert not target.exists()
            raw=measure(b,w)
            assert (raw[:,0].sum((-2,-1))==2**19).all() and (raw[:,0]>0).all()
            with target.open('xb') as f:np.save(f,raw)
            print(b,seal(target),flush=True)
if __name__=='__main__':main(sys.argv[1])
