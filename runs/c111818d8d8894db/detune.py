"""Projected Adam detuning from extra squared gradient induced by a known waveform."""
import numpy as np
from az import response
from pulse import B,D,T


def oscillator(b, age, force, rate=1., lump=False):
    """Include the realized restoring gradient in the induced extra v."""
    q2 = b['V'][:,0]**2
    p = b['s']**2
    v = b['root'][2]/(1-.999**age)
    lam = b['val'][0]
    alpha = (q2/p/v)@q2
    y = u = dev = 0.
    position, scaling = [], []
    for j,eta in enumerate(rate*response.rates(D,age,T),1):
        c = force[j-1]+lam*y
        u = .9*u+.1*c
        dev = .999*dev+.001*c**2
        d = dev/(1-.999**(age+j))
        if lump:
            r = (1+alpha*d)**(-.5)
        else:
            r = (1/(np.sqrt(v+d[...,None]*q2/p)+1e-8))@(q2/p)
        y = (1-eta*.001)*y-eta*r*u/(1-.9**(age+j))
        position.append(y)
        scaling.append(r)
    return np.array(position),np.array(scaling)


def retune(b,age,peak,null,dose=1.):
    phase = 2*np.pi*np.arange(128)/128
    f = np.outer(peak, np.cos(phase))+np.outer(null,np.sin(phase))
    y,_ = oscillator(b,age,f*(dose*np.sqrt(b['val'][0]/B)))
    # Search only the first 64 phases for a null; pi shifts merely change sign.
    return f[:,np.argmax(y[-1])], f[:,np.argmin(abs(y[-1,:64]))]


def pilot(i,age):
    from pulse import read, kernel, waves
    from trials import delta
    b = read('pilot',i,age)
    r = read('dev',i,age)
    lam,q = b['val'][0], b['V'][:,0]
    k,peak,null,_ = waves(kernel(lam,age))
    for arm,f,scale in [('FP',peak,1.),('FQ',null,1.),('Fsmall',peak,.25),('Fbig',peak,2.)]:
        x = f[k-1]*np.sqrt(lam/B)*scale
        u,rho = oscillator(b,age,x)
        y = delta(r[arm],b['s'])[:T]@q
        measured = np.mean([(q*q)@(response.scale(v,age+T)/b['s'])**2 for v in r[arm+'mv'][:,1]])
        print(i,age,arm,'y,model,nmse,rho,actual %.5f %.5f %.5f %.5f %.5f'%(
            y[-1],u[-1], ((u-y)**2).sum()/(y**2).sum(),rho[-1],measured))
