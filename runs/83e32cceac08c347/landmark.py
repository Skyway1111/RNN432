"""Read the intermediate model using inputs only. No target labels for predictors."""
from hashlib import sha256
from io import BytesIO
from subprocess import check_output

from suscept import *

EPS = .10
CALIBRATION = 1894050
N_CAL = 2048
ARCHIVE = 'fce6711d8ae50737b990a5bf77c227b765db204b:runs/39a0bd2ed47bb14b/'
LAG = ('S','O','L','Q','M','M8','X8','runner8','raw','gated','last','dual')


def archived(key):
    raw = check_output(['git','show',ARCHIVE+key+'.npz'])
    print('archive',key,sha256(raw).hexdigest())
    return np.load(BytesIO(raw))


def history():
    with archived('prefix') as z:
        w4,w8 = z['early'],z['w'][:,0]
    with archived('release') as z:
        w = z['w'][:,0]
    assert w.shape==w4.shape==w8.shape==(1280,432)
    return w4,w8,w


def stimulus(seed,n=N_CAL):
    x = np.random.default_rng(seed).standard_normal((n,10))
    return x,center(x).T/n,center(I[x.argmax(1)]).T/n,center(I[x[:,:8].argmax(1)]).T/n,center(I[x[:,:8].argsort(1)[:,-2]]).T/n


def landmark(v,stim):
    x,c,mc,mc8,sc8 = stim
    a,r,o = weights(v.astype(float))
    o = center(o)
    h = prefix(x,a,r)
    m,z,p = suffix(h,x,a,r,o)
    sd,_ = scales(h)
    s,V = scales(z)
    g,b = m>0,z>0
    L,B = gates(o,r,sd,g,b)
    tau = max(np.linalg.norm(L)*EPS*np.sqrt(6/10)/np.pi,.05)
    Q = soft(p,r,o,sd,g,b,EPS,tau)
    U = c@z/safe(s)
    O = o*s
    M = mc@z/safe(s)
    M8 = mc8@h/safe(sd)
    X8 = c@h/safe(sd)
    X8[8:] = 0.
    runner8 = sc8@h/safe(sd)
    last = center(O[:8])
    raw = eigen(r)
    gate = eigen((g.mean(0)+b.mean(0))[:,None]*.5*r)
    normalized = lambda v: v[:5]/max(np.sum(v[:5]),1e-20)
    dual = np.linalg.solve(V+.01*np.eye(16),U.T).T
    spec = np.stack([*(spectrum(d) for d in (U,O,L,Q,M,M8,X8,runner8)),
                     normalized(raw),normalized(gate),spectrum(np.pad(last,((0,2),(0,0)))),spectrum(dual)])
    ang = np.array([theta(center(k[:8])) for k in (U,O,L,Q,M,M8,X8)]+[raw[-2],gate[-2]])
    return spec,ang,Q


def compute(w,stim,keep=False):
    rows = [landmark(v,stim) for v in w.reshape(-1,432)]
    out = [np.stack(q).reshape(*w.shape[:-1],*q[0].shape) for q in zip(*rows)]
    return out if keep else out[:2]


def calibration(n):
    st = process_time()
    out = {}
    w4,w8,w = history()
    stim = stimulus(1899971)
    for k,v in [('a',w4),('b',w8),('t',w)]:
        data,angle = compute(v[:n],stim)
        out[k],out[k+'ang'] = data,angle
        print('archive',k,data.shape,'seconds',process_time()-st)
        print('mean angular step',np.mean(angle,axis=0).round(1))
    np.savez(WORK/f'cal-{n}.npz',**out)


def land(dev,start,n,branch):
    w = np.concatenate([arrays(dev,i,branch+'1')['w'][:,:,-2:] for i in range(start,start+n,8)])
    st = process_time()
    stim = stimulus(1899971 if dev else CALIBRATION)
    out = {}
    for j,k in enumerate(['a','b']):
        sp,ang,q = compute(w[:,:,j],stim,True)
        out[k],out[k+'ang'] = sp,ang
        if j==1:
            out['q'] = q
        print(branch,k,sp.shape,'seconds',process_time()-st)
    return out


if __name__=='__main__':
    calibration(int(sys.argv[1]))
