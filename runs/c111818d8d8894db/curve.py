"""One-dimensional restoring force measured only at the cut, on an independent panel."""
import numpy as np
from az import response, field
from pulse import D,N,T,B,kernel,waves,panel,projected_noise


def profile(b,i,age,order=12):
    w = b['root'][0]
    d = b['s']*b['V'][:,0]
    lam = b['val'][0]
    amp = max(waves(kernel(lam,age))[-1])*np.sqrt(lam/B)
    x = panel(i,8,order)
    z = np.linspace(-2.5,2.5,21)*amp
    g = np.array([projected_noise(field.unpack(w+y*d,D,N),x,d)[0] for y in z])
    return np.stack([z,(g-g[::-1])/2])


def advance(b,age,force,profile):
    q2 = b['V'][:,0]**2
    p = b['s']**2
    v = b['root'][2]/(1-.999**age)
    y = u = dev = 0.
    position = []
    for j,eta in enumerate(response.rates(D,age,T),1):
        c = force[j-1]+np.interp(y,*profile)
        u = .9*u+.1*c
        dev = .999*dev+.001*c**2
        d = dev/(1-.999**(age+j))
        r = (1/(np.sqrt(v+d[...,None]*q2/p)+1e-8))@(q2/p)
        y = (1-eta*.001)*y-eta*r*u/(1-.9**(age+j))
        position.append(y)
    return np.array(position)


def dev(i,age):
    from pulse import read, path
    from trials import delta
    from detune import oscillator
    b = read('pilot',i,age)
    r = read('dev',i,age)
    lam,q = b['val'][0],b['V'][:,0]
    k,peak,null,_ = waves(kernel(lam,age))
    f = np.stack([peak[k-1],null[k-1],.25*peak[k-1],2*peak[k-1]],1)*np.sqrt(lam/B)
    y = np.stack([delta(r[a],b['s'])[:T]@q for a in ('FP','FQ','Fsmall','Fbig')],1)
    cp = profile(b,i,age)
    z = np.stack([y,path(lam,f,age),oscillator(b,age,f)[0],advance(b,age,f,cp)])
    print(i,age,'force slopes',np.round(cp[1,11::3]/cp[0,11::3]/lam,3),'nmse',
          np.round(((z[1:]-y)**2).sum((1,2))/(y**2).sum(),3),'final',np.round(z[-1,-1]/z[1,-1,0],2), np.round(y[-1]/z[1,-1,0],2))
    return z
