from pulse import *
def variance(lam,eta,age=AGE):
    # unit independent gradient variance, weighted by batch noise later
    X=Y=Z=0.
    out=[]
    for j,rate in enumerate(eta):
        g=rate/(1-.9**(age+j+1))
        damp=1-.001*rate
        up=.1*lam
        var=.81*Y+.01+up*(up*X+1.8*Z)
        cross=.9*Z+up*X
        X=damp*damp*X+g*g*var-2*g*damp*cross
        Z=damp*cross-g*var
        Y=var
        out.append(X)
    return np.stack(out)
def crossing(y):
    # first flip relative to first sign. No crossing gets the censoring step plus one.
    flip=y[1:]*y[0]<0
    return np.where(flip.any(0),np.argmax(flip,axis=0)+2,len(y)+1)
def corr(y,x,wt=1.):
    return (np.sum(y*x*wt)/np.sqrt(np.sum(y*y*wt)*np.sum(x*x*wt)))
def diagnostic(f,a,size):
    d,n=size
    lam=f['lam'].clip(0)
    eta=f['eta']
    U=f['Q'];sc=f['sc']
    x=f['pred']
    result={}
    for j,r in enumerate(RATE):
        z=(a[:,j*3+1]-a[:,j*3])/sc
        e=z@U
        y=x[j]
        p=y@U
        for i,lo,hi in [(0,1,8),(1,1,16),(2,1,32),(3,16,64)]:
            sl=slice(lo,hi)
            v=z[sl]
            tr=e[sl]
            o=p[:,sl]
            key=f'{j}/{i}/'
            result[key+'H_err']=np.sum((o-tr)**2*lam,axis=(1,2))
            result[key+'H_true']=np.sum(tr**2*lam)
            result[key+'P_err']=np.sum((o-tr)**2,axis=(1,2))
            result[key+'P_true']=np.sum(tr**2)
            def rec(m):return (m@U.T*sc)[...,d:d*(d+1)]
            rv=rec(tr)
            xp=rec(o)
            result[key+'R_sign']=(.5+.5*np.sign(rv)*np.sign(xp)).mean((1,2))
            result[key+'R_err']=np.sum((xp-rv)**2,axis=(1,2))
            result[key+'R_true']=np.sum(rv**2)
            result[key+'first_same']=np.mean(np.sign(rv)*np.sign(rec(e[0]))>0)
            for q in [1,4]:
                result[key+'top'+str(q)]=np.mean(.5+.5*np.sign(o[:,:,:q])*np.sign(tr[:,:q]),axis=(1,2))
        skill=crossing(e)
        expected=crossing(p[0])
        result[f'{j}/flips']=np.stack([skill,expected])
        result[f'{j}/signs']=np.stack([np.sign(e[:,0]*e[0,0]),np.sign(p[0,:,0]*p[0,0,0])])
        # Expected movement power of the difference between independent streams and the paired first pulse
        v=variance(lam,eta*r)
        p2=pulse(lam,eta*r)[:,0]**2
        for idx,b in ((0,1024),(6,256),(8,4096)) if j==0 else ((3,1024),):
            w=(a[:,idx+(2 if idx<6 else 1)]-a[:,idx])/sc
            R=w@U
            for kind,h in [('H',lam),('scale',1.)]:
                c=f['noise']*1024/b
                theory=np.stack([2*v*c,2*v*(lam/b),2*p2*c,2*p2*(lam/b)])
                val=np.column_stack([(R*R*h).sum(1),(theory*h).sum(2).T,(e*e*h).sum(1)])
                result[f'{j}/{b}/variance_{kind}']=val
    return result
def print_stats(stats):
    for i,rate in enumerate(RATE):
        for t in (0,1,2,3):
            key=f'{i}/{t}/'
            for var in ('H','P','R'):
                sq=stats[key+var+'_err'].sum(0)/stats[key+var+'_true'].sum()
                print('rate',rate,'t',t,var,'error',sq.round(3))
            print('sign R',stats[key+'R_sign'].mean(0).round(3),'top',stats[key+'top1'].mean(0).round(3))
        flips=stats[f'{i}/flips'][:,:,0]
        print('top times',flips.T)
        print('mean flip',flips.mean(0),'mae',np.abs(flips[:,0]-flips[:,1]).mean(),'within',np.mean(abs(flips[:,0]-flips[:,1])<=1))
        print('top sign',np.round(stats[f'{i}/signs'][:,:,:16].mean(0),2))
        for b in (256,1024,4096) if i==0 else [1024]:
            for key in ('H','scale'):
                v=stats[f'{i}/{b}/variance_{key}'].mean(0)
                print('batch',b,key,'mean variance actual/predicted')
                for sl in [slice(0,8),slice(8,16),slice(16,32),slice(32,64)]:
                    z=v[sl].mean(0)
                    print(sl.stop,*np.round([z[0],z[0]/z[1],z[0]/z[2],z[-1]/z[3],z[-1]/z[4]],5))
def collect_dev(size,g):
    a=[]
    for s in g:
        f=dict(np.load(outdir/f'test{s}_{size[0]}.npz'))
        a.append(diagnostic(f,f['a'],size))
    print('size',size)
    stats={k:np.stack([v[k] for v in a]) for k in a[0]}
    print_stats(stats)
if __name__=='__main__':
    for size in sizes[::-1]:collect_dev(size,cohort[:12])
