"""Prospective effect of isotropic prefix perturbations from clean suffix readouts."""
from probe import *


def boundary(score,r,o,sd,g,h,eps):
    # For two leading affine logits, response on a full ± pair is 2 phi(gap/s) times unit normal.
    idx = np.argpartition(score,-2,axis=1)[:,-2:]
    u,v = idx.T
    gap = score[np.arange(len(score)),u]-score[np.arange(len(score)),v]
    slope = (((o[u]-o[v])*h)@r*g)@r*sd
    size = np.maximum(np.sqrt(np.einsum('ij,ij->i',slope,slope)),1e-20)
    z = gap/(eps*size)
    return (I[u]-I[v]).T@(slope*(np.sqrt(2/np.pi)*np.exp(-.5*z*z)/size)[:,None])/len(gap)


def soft(score,r,o,sd,g,h,eps,tau):
    p = np.exp((score-score.max(1,keepdims=True))/tau)
    p /= p.sum(1,keepdims=True)
    # 2 eps E[(diag p − p p') J]/tau, no edit.
    co = p@o
    ans = np.zeros_like(o)
    for j,q in enumerate(o):
        f = (q-co)*(h*p[:,j:j+1])
        ans[j] = (f@r*g).sum(0)@r*sd
    return ans*(2*eps/tau/len(g))


def build(v,xc,eps):
    a,r,o = weights(v.astype(float))
    o = center(o)
    hc = prefix(xc,a,r)
    m,z,p = suffix(hc,xc,a,r,o)
    sd,V = scales(hc)
    q,_ = scales(z)
    g,h = m>0,z>0
    L,B = gates(o,r,sd,g,h)
    old = o*q
    A = boundary(p,r,o,sd,g,h,eps)
    # Gumbel noise of matched iid RMS under mean transfer.
    tau0 = np.linalg.norm(L)*eps*np.sqrt(6/10)/np.pi
    tau = max(tau0,.05)
    Q = dict(avg=L,ind=B,head=old,pair=A)
    for name,t in [('one',1.),('soft',tau),('wide',tau*2),('low',tau/2)]:
        Q[name] = soft(p,r,o,sd,g,h,eps,t)
    for name,Y in [('linear',L),('phase',old),('smooth',Q['soft'])]:
        Q[name+'2'] = rank2(Y)@Y
        Q[name+'F'] = fproj(spectrum(Y).argmax()+1)@Y
    return (a,r,o,sd),Q


def compare(v,x,eta,xc,eps):
    (a,r,o,sd),pred = build(v,xc,eps)
    h = prefix(x,a,r)
    plus,minus = perturbed(h,x,a,r,o,eta*eps*sd)
    change = plus!=minus
    u,v = plus[change],minus[change]
    e = eta[change]
    Q = susceptibility([plus,minus],eta)
    sig = spectrum(Q)
    result = {}
    for k,w in pred.items():
        z = e@w.T
        best,worst = z.argmax(1),z.argmin(1)
        i = np.arange(len(z))
        score = z[i,u]-z[i,v]
        hit = ((best==u).mean()+(worst==v).mean())*.5
        exact = ((best==u)&(worst==v)).mean()
        result[k] = [((sig-spectrum(w))**2).sum(),(Q*w).sum()/max(np.linalg.norm(Q)*np.linalg.norm(w),1e-12),
                     np.linalg.norm(Q-w)/np.linalg.norm(Q),(score>0).mean(),hit,exact]
    return sig,result


def demo(n):
    w = np.concatenate([arrays(True,i,'A2')['w'][:,:5,-1] for i in range(0,n,8)])
    rng = np.random.default_rng(1899962)
    x = rng.normal(size=(8192,10))
    xc = rng.normal(size=(2048,10))
    eta = rng.normal(size=(len(x),16))
    for eps in (.05,.10):
        st = process_time()
        out = [compare(v,x,eta,xc,eps) for v in w.reshape(-1,432)]
        z = np.stack([s for s,_ in out]).reshape(n,5,5)
        print('size',eps,'time',process_time()-st,'mean',z.mean((0,1)).round(3),
              'L-H difference',(z[:,1:3]-z[:,3:5]).mean((0,1)).round(4))
        print('model spectral error, cos, relerr, sign, one, both')
        for k in out[0][1]:
            print(k,np.array([o[k] for _,o in out]).mean(0).round(5))


if __name__=='__main__':
    demo(int(sys.argv[1]))
