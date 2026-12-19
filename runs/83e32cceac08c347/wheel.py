"""Secondary continuous-angle diagnostics and causal time course (#ledger)."""
from causal import *


def wheel(q):
    # Plane coordinates include both singular values in the standardized metric.
    x = center(q[:8])
    a,s,_ = np.linalg.svd(x,full_matrices=False)
    z = a[:,0]*s[0]+1j*a[:,1]*s[1]
    w = np.conj(z[:-1])*z[1:]
    r = np.divide(w,np.abs(w),out=np.zeros_like(w),where=abs(w)>0).mean()
    angle = abs(np.rad2deg(np.angle(r)))
    energy = (s[:2]@s[:2])/max(1e-30,s@s)
    share = s[1]/max(1e-30,s[0])
    return np.array([angle,abs(r),energy,share])


def coherent(x):
    return (x[...,1]>.8)&(x[...,2]>.6)&(x[...,3]>.15)


def readout(v,cal):
    a,r,o = weights(v.astype(float))
    h = prefix(cal,a,r)
    u,t,z = suffix(h,cal,a,r,o)
    sd,V = scales(t)
    return wheel(o*sd),wheel(center(I[cal.argmax(1)]).T@t/safe(sd)),(eigen(r)[-2],
            eigen(((u>0).mean(0)+(t>0).mean(0))[:,None]*r/2)[-2])


def census(w,q,cal):
    def one(v,p):
        head,lead,eig = readout(v,cal)
        return np.r_[head,lead,wheel(p),eig]
    return np.stack([one(v,p) for v,p in zip(w.reshape(-1,432),q.reshape(-1,10,16))]).reshape(*w.shape[:-1],14)


def inspect(dev,start,stop):
    cal = stimulus(1899971 if dev else CALIBRATION)[0]
    for i in range(start,stop,BLOCK):
        w = arrays(dev,i,'A2')['w'][:,:,-1]
        q = arrays(dev,i,'causal')['q']
        out = census(w,q,cal)
        write(path(dev,i,'wheel'),wheel=out)


def temporal(dev,start,stop):
    cal = stimulus(1899971 if dev else CALIBRATION)[0]
    p = evaluation(dev)
    eta = noise(dev)
    def single(v):
        y = response(v,cal,p,eta,None,None,full=False)
        q = y['q']
        return np.r_[y['spec'],y['choice'],theta(center(q[:8])),wheel(q)]
    st = process_time()
    for i in range(start,stop,BLOCK):
        z = arrays(dev,i,'cut')
        seq = [np.stack([z['w'],z['s'][:,:,0]],2),arrays(dev,i,'A1')['w'],arrays(dev,i,'A2')['w']]
        data = {}
        for name,w in zip(('cut','a','b'),seq):
            rows = [single(v) for v in w.reshape(-1,432)]
            data[name] = np.stack(rows).reshape(*w.shape[:-1],-1)
        np.testing.assert_array_equal(data['b'][:,:,-1,:5],arrays(dev,i,'causal')['spec'])
        write(path(dev,i,'time'),**data)
        print('through',i+8,'CPU s',process_time()-st)


def old():
    with np.load('data/models.npz') as z:
        for key in ('example','s0','s1','s2','s3','s4'):
            w = np.concatenate([z[key+'.'+part].ravel() for part in ('Wi','Wh','Wo')])
            cal = stimulus(1899971)[0]
            o,m,r = readout(w,cal)
            print(key,'standardized readout turn,resultant,power,ratio',o.round(3),
                  'max',m.round(3),'raw,gated',np.round(r,1),'clean',coherent(o))


if __name__=='__main__':
    if sys.argv[1]=='old':
        old()
    else:
        _,mode,which,i,j = sys.argv
        assert mode in ('dev','held') and which in ('wheel','time')
        (inspect if which=='wheel' else temporal)(mode=='dev',int(i),int(j))
