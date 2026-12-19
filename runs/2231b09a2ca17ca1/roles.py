"""Record geometry. Context-specific thresholds for actual prefix states."""
from spec import *


def best(score,mask):
    return np.where(mask,score,np.inf).argmin() if mask.any() else score.argmin()


def measure(w,x,prefix):
    a,r,o = w
    h,p = field.states(w,x)
    pred = p.argmax(1)
    ix = (-x).argsort(axis=1)
    M,Y,T = ix[:,:3].T
    gamma,u = impulse.pulse(w)
    loss = np.sqrt(((gamma-1)**2).mean(1))
    c = best(loss,a>0)
    m = loss.argmin()
    # Threshold response to real prefixes, and actual positive increment.
    e = (h[-2]@r.T + prefix[:,None]*a)
    tv = np.sqrt(np.mean(e*e,axis=0))/abs(a)
    b = tv.argmin()
    inc = h[-1]-(x[:,-1]-prefix).clip(0)[:,None]*a
    iv = np.sqrt(np.mean(inc*inc,axis=0))/abs(a)
    d = best(iv,a>0)
    z = h[-1]@o.T
    return np.array([loss[c],loss[m],a[m]>0,a[b]>0,tv[c],tv[b],iv[d],c==d,-r[c,c],
                     -r[d,d],np.mean(pred==Y),np.mean(pred==M),np.mean(pred==T),
                     np.mean(pred[Y==9]==9),np.mean(pred[M==9]==Y[M==9]),z.std(1).mean()])


if __name__=='__main__':
    data = load(CACHE/'dev32_65536.npz')
    print('age then arms: positive pulse, best, best positive frequency, actual positive, positive and min threshold, increment, identified, self pulse, self data, acc, max, third, ylast, mlast, std')
    for i,t in enumerate((4096,8192,16384,32768,65536),4):
        out = []
        for j,models in enumerate(data['w'][:,:,i]):
            x = np.random.default_rng(DEV+600+j).normal(size=(2048,10))
            prefix = x[:,:-1].max(1).clip(0)
            out.append([measure(unpack(w),x,prefix) for w in models])
        print(t)
        np.save(CACHE/f'roles{t}.npy',np.array(out))
        for k,r in zip(data['arms'],np.mean(out,0)):
            print(k,' '.join(f'{v:.3f}' for v in r))
