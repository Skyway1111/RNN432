from native_prefix import *
from az import response

keys=('full','reset','distill','impulse','inertia','velocity','repeat_m','fixed','diag','scramble','K','low','cut','step','decay','zero_m','keep','reverse','ridge')
def natural_gradient(w,x):
    d=len(w.Wi)
    y=np.argsort(x,1,kind='stable')[:,-2]
    p=0
    for i in range(0,len(x),4096):
        z=x[i:i+4096]
        h,delta=field.states(w,z)
        delta[np.arange(len(z)),y[i:i+len(z)]]-=1
        dh=field.backward(w,h,delta)
        a=np.einsum('mti,mt->i',dh,z)
        r=dh.swapaxes(0,1).reshape(-1,d).T@h[:-1].reshape(-1,d)
        o=delta.T@h[-1]
        p+=field.pack((a,r,o))
    return p/len(x)
def charge(d,age,times):
    eta=response.rates(d,age,times[-1])
    w=np.arange(1,times[-1]+1)
    sl=np.asarray(times)-1
    return np.cumsum(eta*.9**w/(1-.9**(age+w)))[sl]/np.cumsum(eta/(1-.9**(age+w)))[sl]
def projection(state,size,age,g,grams,seed,times=horizons):
    p,m,v=state
    d,n=size
    s=response.scale(v,age)
    A,K=grams
    scales=response.rates(d,age,times[-1])
    cap=36/scales.max()
    lam,U=response.modes(A,s)
    h=response.transfer(lam.clip(0,cap),d,age,times)
    def pieces(h,U,s=s):
        y=h*(np.stack((s*m,s*g,p/s))@U)
        return (y@U.T*s).swapaxes(0,1)
    M,G,W=pieces(h,U)
    M0,G0,W0=pieces(response.transfer(lam*0,d,age,times),np.eye(len(s)))
    K=K*(s*s@np.diag(A))/(s*s@np.diag(K))
    l,Q=response.modes(K,s)
    r=np.random.default_rng(seed).choice([-1.,1.],len(s))
    vv=np.diag(A)*s**2
    diag=pieces(response.transfer(vv.clip(0,cap),d,age,times),np.eye(len(s)))
    sh=pieces(h,U*r[:,None])
    naive=pieces(response.transfer(l.clip(0,cap),d,age,times),Q)
    def extend(taper):return ((taper*(s*m@U))@U.T)*s
    h0=response.transfer(lam*0,d,age,times)[:,0]
    alpha=scales.cumsum()[np.asarray(times)-1,None]
    low=extend(h0*(alpha*lam<1))
    ridge=extend(h0/(1+alpha*lam))
    vel=M0/charge(d,age,times)[:,None]
    guesses=dict(full=M+G+W,reset=G+W,distill=M+W,impulse=M,inertia=M0+W0,velocity=vel+W0,
                 repeat_m=M+extend(h[:,1])+W,fixed=M0+G0+W0,diag=diag[0]+diag[2],scramble=sh[0]+sh[2],K=naive[0]+naive[2],
                 low=low+W0,cut=M/charge(d,age,times)[:,None]+W,step=G0+W0,decay=W,zero_m=W0,keep=M+G,reverse=-M+G+W,ridge=ridge+W0)
    return np.stack([guesses[k] for k in keys],1),np.array([lam.max()*scales.max(),l.max()*scales.max()])
def direct_check(state,size,age,g,grams,values):
    p,m,v=state
    s=response.scale(v,age)
    H=grams[0];d,n=size
    for k in ['full','distill','reset','reverse','inertia']:
        y=np.zeros_like(p)
        q={'reset':m*0,'reverse':-m}.get(k,m)
        for j,eta in enumerate(response.rates(d,age,horizons[-1]),1):
            t=(g*0 if k in ['distill','inertia'] else g)+(H@y if k!='inertia' else 0)
            q=.9*q+.1*t
            y-=eta*(s*s*q/(1-.9**(age+j))+.001*(p+y))
            if j in horizons:np.testing.assert_allclose(y,values[horizons.index(j),keys.index(k)],atol=1e-10,rtol=1e-8)
def pilot():
    for s in range(2):
        for size in sizes:
            d,n=size
            w=np.load(datafile(s,size))['states']
            grams=np.load(datafile(s,size,'pilotg'))['grams']
            x=ndtri(qmc.Sobol(n,scramble=True,seed=864810+n).random_base2(14))
            ix=slice(d,d+d*d)
            for age,v,H in zip(ages,w,grams):
                g=natural_gradient(field.unpack(v[0],d,n),x)
                pp,e=projection(v,size,age,g,H,s)
                direct_check(v,size,age,g,H,pp)
                print(s,size,age,'stability',e.round(2),'distill/full ratio 64',round(np.linalg.norm(pp[3,2])/np.linalg.norm(pp[3,0]),5),'charge',round(charge(d,age,horizons)[3],5))
if __name__=='__main__':pilot()
