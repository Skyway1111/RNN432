"""Local potential with a quadratic drive to undriven directions."""
import numpy as np

from az import field, response
from pulse import D, N, T, B, panel, kernel, waves


def force(w, x):
    model = field.unpack(w,D,N)
    h,p = field.states(model,x)
    p[np.arange(len(x)), x.argsort(1)[:,-2]] -= 1.
    return field.minibatch(model,x,h,p)[0]


def potential(b,i,age,order=13,scale=1.):
    w,s,lam,V = b['root'][0],b['s'],b['val'],b['V']
    x = panel(i,8,order)
    a = scale*max(waves(kernel(lam[0],age))[-1])*np.sqrt(lam[0]/B)
    f0,fp,fm = np.stack([force(w+offset*s*V[:,0],x) for offset in (0.,a,-a)])*s@V
    return (fp+fm-2*f0)/(2*a**2), ((fp-fm)[0]/(2*a)-lam[0])/a**2, a


def simulate(b,age,f,pot,adaptive=True,cross=True,cubic=True):
    lam,V = b['val'],b['V']
    c3 = pot[1] if cubic else 0.
    c2 = pot[0].copy()
    c2[0] = 0.
    if not cross:
        c2.fill(0.)
    q2 = V[:,0]**2
    p = b['s']**2
    v = b['root'][2]/(1-.999**age)
    z = np.zeros((f.shape[1],len(lam)))
    u = dev = 0.
    out = []
    for j,eta in enumerate(response.rates(D,age,T),1):
        y = z[:,0]
        vlim = np.clip(y,-pot[2],pot[2])
        g = z*lam+np.outer(vlim*(2*y-vlim),c2)
        g[:,0] += f[j-1]+2*vlim*(z@c2)+c3*y*vlim**2
        u = .9*u+.1*g
        z = z*(1-.001*eta)-eta*u
        if adaptive:
            dev = .999*dev+.001*g[:,0]**2
            d = dev/(1-.999**(age+j))
            r = (1/(np.sqrt(v+d[:,None]*q2/p)+1e-8))@(q2/p)
            z[:,0] += eta*(1-r)*u[:,0]
        out.append(z)
    return np.array(out)


def dev(i,age,order=13,scale=1.):
    from pulse import read, path
    from trials import delta
    b = read('pilot',i,age)
    r = read('dev',i,age)
    lam,q = b['val'][0],b['V'][:,0]
    k,peak,null,_ = waves(kernel(lam,age))
    f = np.stack([peak[k-1],null[k-1],.25*peak[k-1],2*peak[k-1]],1)*np.sqrt(lam/B)
    y = np.stack([delta(r[a],b['s'])[:T]@q for a in ('FP','FQ','Fsmall','Fbig')],1)
    pot = potential(b,i,age,order,scale)
    z = np.stack([y,path(lam,f,age),*(simulate(b,age,f,pot,*flags)[:,:,0] for flags in
        ((True,False,False),(True,False,True),(True,True,False),(True,True,True)))])
    print(i,age, 'nmse',np.round(((z[1:]-y)**2).sum((1,2))/(y**2).sum(),3),'final',
          np.round(z[-1,-1]/z[1,-1,0],2), np.round(y[-1]/z[1,-1,0],2))
    return z
