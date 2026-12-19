"""Independent C++ decisions and vectorized suffix integration on natural edits."""
from scipy.special import ndtr,softmax
from audit import *


def prefix(x,a,r):
    h = np.zeros((len(x),16))
    for col in x[:,:8].T:
        h = np.maximum(col[:,None]*a+h@r.T,0.)
    return h


def predict(model,cal,x,y,decision):
    # X is in plus/minus blocks. The full suffix is used only for calibration.
    u,v = decision.reshape(2,-1)
    i = np.flatnonzero((u!=v)&(y[0]==y[1]))
    u,v,t = u[i],v[i],y[0,i]
    hist = np.bincount(abs(u.astype(int)-v),minlength=10)
    a,r,o = np.split(model.astype(float),[16,272])
    r,o = r.reshape(16,16),o.reshape(10,16)
    o -= o.mean(axis=0)
    h = prefix(cal,a,r)
    m = np.maximum(h@r.T+cal[:,8,None]*a,0.)
    z = m@r.T+cal[:,9,None]*a
    joint = (z>0).astype(float).T@(m>0)/len(cal)
    jac = o@(joint*r)@r*h.std(0)
    tau = max(.05,np.linalg.norm(jac)*.1*np.sqrt(.6)/np.pi)
    p = x[np.r_[i,i+len(y[0])],:8]
    h8 = prefix(p,a,r)@r.T
    j,k = np.sort(p,axis=1)[:,-2:].T
    prob = np.diff(np.vstack([np.zeros(len(j)),ndtr(j),ndtr(k),np.ones(len(j))]),axis=0)
    numerator = np.exp(-np.square(np.stack([j,k]))/2)/np.sqrt(2*np.pi)
    node = -np.diff(np.pad(numerator,((1,1),(0,0))),axis=0)/prob
    grid = (np.sqrt(3)*np.arange(-1,2)[:,None],np.array([[1.],[4.],[1.]])/6)
    tab = []
    for pts,wt in ((np.zeros((1,1)),np.ones((1,1))),grid,(node,prob)):
        s = np.maximum(h8+pts[:,:,None]*a,0.)@r.T
        q = np.maximum(s[:,None]+pts[None,:,:,None]*a,0.)@o.T
        r0 = softmax(q/tau,axis=-1)
        plus,minus = np.split(np.sum(r0*(wt[:,None]*wt[None,:])[...,None],axis=(0,1)),2)
        d = plus-minus
        row = np.arange(len(i))
        diff = d[row,u]-d[row,v]
        pos,neg = d==d.max(1,keepdims=True),d==d.min(1,keepdims=True)
        top,btm = pos[row,u]/pos.sum(1),neg[row,v]/neg.sum(1)
        tab.append([len(i),(.5+.5*np.sign(diff)).sum(),(top+btm).sum(),top@btm,
                    top@(u!=t)+btm@(v!=t),(u!=t).sum()+(v!=t).sum()])
    return hist,np.array(tab)


def generate(dev,new):
    seed = 1899830 if dev else (1896501 if new else 1896500)
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(4096,10))
    delta = np.pad(.1*rng.normal(size=(4096,8)),((0,0),(0,2)))
    q[:,:8] *= np.sqrt(.99)
    x = np.vstack([q+delta,q-delta])
    y = np.argpartition(x,8,axis=1)[:,8].reshape(2,-1)
    seed = 1899971 if dev else (1896502 if new else 1894050)
    return x,y,np.random.default_rng(seed).normal(size=(2048,10))


def run_check(n,dev,new):
    if dev:
        with np.load(CACHE/'dev-0000-A2.npz') as z:
            w = z['w'][:n,:,-1]
    else:
        with np.load(ROOT/'weights.npz') as z:
            w = z['a'][192:192+n]
    assert len(w)==n
    x,y,cal = generate(dev,new)
    rows = []
    st = process_time()
    for i in range(0,n,8):
        a = w[i:i+8].reshape(-1,432)
        _,c = check(a,(cal,x,np.zeros((len(x),16))))
        rows.extend(predict(v,cal,x,y,r) for v,r in zip(a,c[:,:,0]))
    lag,score = [np.asarray(v).reshape(n,25,*v[0].shape) for v in zip(*rows)]
    print('Independent natural panel, fresh',new,'n',n,'CPU s',process_time()-st)
    if not dev and not new:
        with np.load(ROOT/'natural.npz') as ref:
            np.testing.assert_array_equal(lag,ref['lag'][:n,:,0])
            gap = abs(score-ref['score'][:n,:,0,10:13])
            print('largest count error',gap.max(),'summed absolute',gap.sum())
            np.testing.assert_allclose(gap,0,rtol=0,atol=1e-7)
    u = score.sum(1)
    print('Pooled assignment, exact, both, exact wrong')
    for k,s in zip(('zeroP','grid9','roles9'),u.transpose(1,0,2)):
        a,b,c,d,e,f = s.sum(0)
        print(k,b/a,c/(2*a),d/a,e/f)
    print('Gain over grid9 in assignment, exact, both and wrong, 95% paired bootstrap')
    z = u[:,2]-u[:,1]
    b = u[:,1]
    num = z[:,[1,2,3,4]]
    den = b[:,[0,0,0,5]]*[1,2,1,1]
    wt = np.random.default_rng(1896503).multinomial(n,np.ones(n)/n,10000)
    print(np.column_stack((num.sum(0)/den.sum(0),np.quantile((wt@num)/(wt@den),[.025,.975],axis=0).T)))
    s = lag@(COS[0]-COS[3])/np.maximum(1,lag.sum(2))
    print('J of moving choice spacing, unchanged target')
    for key,ids in zip(CONDITIONS,GROUPS):
        a,b = np.split(s[:,ids],2,1)
        print(key,ci((a-b).mean(1)*.5).round(6))


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('dev','same','new')
    run_check(int(sys.argv[2]),mode=='dev',mode=='new')
