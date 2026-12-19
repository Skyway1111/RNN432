"""Will a steered connection persist after ordinary training resumes?"""
import sys
from pathlib import Path
import numpy as np
from az import field,response
import bridge as b
from time import process_time
from hashlib import sha256
ROOT=Path(__file__).parent
ARM=np.array([0,1,2,4,5,6])
AGE=4160
TAPS=[0,1,4,16,64,256,1024]
def fork(z):
    all=z[ARM]
    v=z[:2].copy()
    m=v.copy();m[:,:,1]=v[:,:,1].mean(1,keepdims=True)
    w=m.copy();w[:,:,2]=v[:,:,2].mean(1,keepdims=True)
    o=v.copy();o[:,:,0]=v[:,:,0].mean(1,keepdims=True)
    return np.concatenate([all,m,w,o],axis=0)
def load(s):return dict(np.load(ROOT/f'{s}.npz'))
def project(q,x):
    # Use the same Hessian for the local predictions under the two selectors.
    u=q[0].mean(0)
    w=field.unpack(u[0],16,10)
    H,K=response.curvature(w,x)
    ss=response.scale(u[2],AGE)
    K*=np.trace(H)/np.trace(K)
    diag=np.diag(H)
    results={}
    d=q[:,0]-q[:,1];dw,dm,dv=d.transpose(1,0,2)
    for name,M in [('full',H),('flat',K),('diag',np.diag(diag)),('direct',np.zeros_like(K))]:
        eig,U=response.modes(M,ss)
        rate=response.rates(16,AGE,TAPS[-1])
        a=response.propagate(eig,rate,AGE,displacement=1.)[TAPS]
        m=response.propagate(eig,rate,AGE,moment=1.)[TAPS]
        pw=dw/ss@U;pm=dm*ss@U
        y=a[:,None]*pw
        if name=='full':
            results['nomom']=(y@U.T)*ss
            results['eig']=eig
            results['rawamp']=pw
        y=y+m[:,None]*pm
        results[name]=(y@U.T)*ss
        np.testing.assert_allclose(results[name][0],dw,atol=1.e-12)
    return results
def run(z,s,stops=TAPS):
    rng=np.random.default_rng([3440001,s])
    out=[z.copy()]
    a=z.copy()
    for t in range(stops[-1]):
        x,y=b.batch(rng,10)
        for h in a.reshape(-1,3,432):
            g=b.standard(field.unpack(h[0],16,10),x,y)
            b.step(h,g,AGE+t,16)
        if t+1 in stops:out.append(a.copy())
    return np.stack(out)
def predict(s):
    v=load(s)
    z=fork(v['state'])
    x=np.random.default_rng([3440000,s]).normal(size=(4096,10))
    pred=project(z,x)
    return dict(site=v['site'],seed=s,**pred)
def pilot(s):
    t=process_time();d=ROOT/'pilot';d.mkdir(exist_ok=True)
    pred=predict(s)
    e=pred['site']
    print('predict',s,e,pred['eig'][0],np.round(pred['full'][:,:2,e],6),process_time()-t,flush=True)
    z=fork(load(s)['state'])
    y=run(z,s)
    print('observed',s,e,np.round(y[:,:2,0,0,e]-y[:,:2,1,0,e],6),process_time()-t,flush=True)
    np.savez_compressed(d/f'{s}.npz',**pred,obs=y)
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        for s in range(2304000,2304000+int(sys.argv[2])):
            if not (ROOT/'pilot'/f'{s}.npz').exists():pilot(s)
