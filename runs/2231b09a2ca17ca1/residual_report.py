"""Prospective small-model error and mean-displacement correction."""
from residual import *
from paired import Table


def report():
    f=load(ROOT/'resid_pred.npz')
    z=load(ROOT/'resid_obs.npz')
    np.testing.assert_array_equal(f['seeds'],z['seeds'])
    np.testing.assert_array_equal(f['methods'],CONDITIONS)
    n=len(f['seeds'])
    print('P1 supplement new starts n',n,'of 192 losses',z['losses'].sum(),'disjoint',z['disjoint'].sum())
    print('clamp or non-PSD rate max by method',f['clip'].max((0,2,3)))
    pred=f['error'].sum(-1)
    risk=z['error'].sum(-1)
    align=np.array([1.,-1.])
    actual=(z['delta']*align).mean(-1)
    approx=(f['delta']*align).mean(-1)
    for j,name in enumerate(VARIANTS):
        print('arm',name,'tap, mean score suffixes 1+2 and forecasts',*CONDITIONS,
              'then signed delta 1+2, projected odd and π²/(6S²)')
        for k,t in enumerate(TAPS):
            print(t,np.r_[risk[:,:,j,k].mean(0),pred[:,:,j,k].mean(0),actual[:,:,j,k].mean(0),
                          approx[:,-1,j,k].mean(),z['simple'][:,:,j,k].mean()].round(10))
    for subset in (slice(None),slice(0,1),slice(1,2)):
        print('suffix subset',subset)
        t=Table(n,BOOT+9)
        x=pred[:,:,:, -1]
        y=risk[:,subset,:,-1].mean(1)
        w=actual[:,subset,:,-1].mean(1)
        a=x[:,:,0]
        t.add('drift change AN−',a[:,2]-a[:,0],.000010)
        t.add('power change AN−',a[:,1]-a[:,0],-.000002,.000002)
        t.add('odd change vs both AN−',a[:,4]-a[:,3])
        for j,name in enumerate(VARIANTS):
            e=(x[:,:,j]-y[:,j,None])**2
            for k,m in enumerate(CONDITIONS):
                low,high=(.75,1.25) if j==0 else (.85,1.15)
                if k!=4:low,high=-np.inf,np.inf
                t.ratio(name+' error predicted/actual '+m,x[:,k,j],y[:,j],low,high)
                if k<4:
                    t.ratio(name+' individual MSE odd/'+m,e[:,4],e[:,k],upper=.8 if j==0 and k<2 else np.inf)
            t.add(name+' displacement signed',w[:,j],.000045 if j==0 else -np.inf)
            tol=.00002 if j==0 else np.inf
            t.add(name+' signed prediction error odd',approx[:,-1,j,-1]-w[:,j],-tol,tol)
            t.add(name+' signed prediction error simple',z['simple'][:,subset,j,-1].mean(1)-w[:,j])
            t.add(name+' signed center sign precision',z['delta'][:,subset,j,-1]*align>0)
        t.report()


if __name__=='__main__':report()
