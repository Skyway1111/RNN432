"""Audit every planned control with an independent one-step calculation."""
from sim import np, B, initial, rng, engine, radius, RATES, config
from study import methods


def gradient(w,x):
    a=w[:2]
    r=w[2:6].reshape(2,2)
    d=w[8:]-w[6:8]
    u,v=x
    h=np.maximum(u[:,None]*a,0)
    z=np.maximum(h@r.T+v[:,None]*a,0)
    err=1/(1+np.exp(-z@d))-(v<u)
    s=err[:,None]*d*(z>0)
    first=(s@r)*(h>0)
    return np.r_[v@s+u@first,(s.T@h).ravel(),-err@z,err@z]/len(u)


def reference(key,t,old,x,info,sign,bit,scale,actual):
    i,j=divmod(actual%4,2)
    if key=='native': key='native:::'
    design,mode,repeat,control=(key+':::').split(':')[:4]
    if t<1536 and repeat and bit[t//int(repeat)]: i,j=1-i,1-j
    g=gradient(old[0],x)
    update=old.copy()
    z=np.zeros_like(g)
    if t<1536 and design!='native' and design not in ['remove','add'] and control not in ['clock','layers']:
        s=scale[t]
        if design=='L': r=q=min(*abs(g[:2]),*(np.sqrt(2)*abs(g[8:])))
        elif design in ('minN','minV'): r=q=min(s[2:6] if design=='minN' else s[6:])
        elif design in ('ownN','ownV'):
            shift=2 if design=='ownN' else 6
            r,q=s[i+shift],s[j+2+shift]
        elif design in ('N','V'): r=q=s[int(design=='V')]
        else:
            h=int(''.join(c for c in design.split('/')[-1] if c.isdigit()))
            raw='u' in design
            weights=np.ones(len(scale)) if raw else .999**-np.arange(len(scale),dtype=float)
            total=576. if design.startswith('P24') else weights@np.square(scale[:,int(design[0]=='V')])
            r=q=np.sqrt(total/weights[:h].sum()) if t<h else 0.
        z[i]=sign[t,0]*r
        z[8+j]=sign[t,1]*q/np.sqrt(2)
        z[6+j]=-z[8+j]
    flip=z.copy()
    flip[6:]=z[[7,6,9,8]]
    gm=g if mode in ('square','second') else g+z
    raw=np.square(g+z)
    if mode=='first': raw=np.square(g)
    if mode=='flip': raw=np.square(g+flip)
    if mode=='square': raw=np.square(g)+np.square(z)
    update[1]=.9*old[1]+.1*gm
    update[2]=.999*old[2]+.001*raw
    v=update[2].copy()
    if design in ['add','remove'] and t<1536:
        a=gradient(old[0],x[:,:B//2])
        b=gradient(old[0],x[:,B//2:])
        u=.999*info[6:16]+.001*((a-b)/2)**2
        pick=[i,6+j,8+j]
        v[pick]+=(1 if design=='add' else -1)*np.minimum(.75*v[pick],u[pick])
        if t==1535: update[2]=v
    if control.startswith('s') and abs(int(control[1:]))==t+1:
        if '-' in control: update[2]=.999*info[6:16]+.001*g*g
        else: update[2,6:]=.999*info[12:16]+.001*(g+flip)[6:]**2
    lr=.04/np.sqrt(2)*min(1.,t/16384)*.01**(2*t/2**20)
    change=lr*update[1]/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
    update[0]=(1-.001*lr)*old[0]-change
    return update


def audit():
    gen=rng(2139888,122)
    scale=np.abs(gen.normal(size=(1536,10))*.1)
    sign=gen.choice([-1.,1.],(1536,2))
    bit=gen.integers(0,2,1536,dtype=np.int32)
    w=initial(np.arange(2139650,2139750))
    for group in 'UNLV':
        names=methods(group,'train')
        cfg,dose=config(scale,names)
        a=len(cfg)
        errors=[]
        for t in (0,47,255,767,1535,1536,8191):
            old=np.zeros((a,3,10))
            old[:,0]=w[:a]
            old[:,1]=gen.standard_normal((a,10))*.2
            old[:,2]=.01+gen.random((a,10))
            info=np.zeros((a,56))
            info[:,6:16]=gen.random((a,10))
            x=gen.normal(size=(2,B))
            truth=np.stack([reference(names[k//4],t,old[k],x,info[k],sign,bit,scale,k) for k in range(a)])
            for k in range(a-1):
                control=(names[k//4]+':::').split(':')[3]
                if control not in ('global','layer','clock','layers'): continue
                ref=-1 if control in ('global','layer') else k%4
                for part in ([slice(0,2),slice(2,6),slice(6,10)] if control in ('layer','layers') else [slice(0,10)]):
                    target=np.linalg.norm(truth[ref,0,part]-old[ref,0,part])
                    move=truth[k,0,part]-old[k,0,part]
                    if target: truth[k,0,part]=old[k,0,part]+move*target/np.linalg.norm(move)
            z=old.copy()
            engine().run(t,1,a,1536,0,0,radius(),RATES,x,cfg,dose,sign,bit,z,
                         np.zeros((a,3,4),np.int32),info,np.empty((a,10)))
            err=np.max(abs(z-truth),axis=2)
            errors.append(err.max(0))
            if err.max()>1.e-11: raise AssertionError((t,names[err.max(1).argmax()//4],err.max()))
        print('independent all-control one-step W,m,v',group,a*len(errors),np.max(errors,axis=0))


if __name__=='__main__': audit()
