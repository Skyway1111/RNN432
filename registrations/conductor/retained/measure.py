"""Function-level checks for a weight-space prediction."""
from pulse import *
def quadratic(f):
    P=f['pred']
    return np.sum((P@f['evalH'])*P,axis=-1)
def function(out,s,d,n,batch=8192):
    x=np.random.default_rng([3459004,s,d,n]).normal(size=(batch,n))
    y=np.argpartition(x,-2,axis=1)[:,-2]
    levels=[]
    for i in [0,4,5,6]:
        rows=[]
        for pair in out[i]:
            v,u=[b.forward(field.unpack(w[0],d,n),x)[1] for w in pair]
            q,r=b.softmax(v),b.softmax(u)
            # Symmetrized KL divided by squared weight distance, angular disagreement and net accuracy change.
            kl=((q-r)*(v-u)).sum(1)/(2*EPS)**2
            a,c=v.argmax(1),u.argmax(1)
            rows.append([kl.mean(),np.mean(a!=c),np.mean(a==y)-np.mean(c==y),np.mean((v-u)**2)/(2*EPS)**2])
        levels.append(rows)
    return np.array(levels)
def stats(f,out,meas=None):
    e=f['site']
    i,j=np.arange(8),f['at']
    y=(out[:,:,0,0]-out[:,:,1,0])/(2*EPS)
    z=f['pred']
    site=y[:,i,j]
    expected=z[:,:,i,j]
    wu=(y*y).sum(-1)
    we=((z-y)**2).sum(-1)
    h=quadratic(f)
    if meas is None:meas=function(out,int(f['seed']),int(f['d']),int(f['n']),2048)
    return dict(seed=f['seed'],at=j,obs=site,model=expected,feat=f['src'][:,j],pen=f['launch'],norm=wu,resid=we,forecast=h,func=meas,cap=f['eig'][0]*response.rates(int(f['d']),int(f['age']),1024).max())
def merge(xx):return {k:np.stack([x[k] for x in xx]) for k in xx[0]}
def overview(z):
    obs=z['obs'];q=z['model']
    print('N',len(obs),'large',np.max(z['cap']),'degenerate',np.sum(z['pen']<1e-6))
    for t in [4,5,6]:
        r=obs[:,t]
        print('age',STOPS[t],'stats',r.mean(0).round(4),'positive',(r>1e-6).sum(0),'wins',[np.sum(r[:,a]>r[:,b]) for a,b in [(1,2),(4,5),(6,7)]])
        w=q[:,:,t]
        print('mse relative zero site',[np.round(np.sum((w[:,:,v]-r[:,None,v])**2,axis=(0,2))/np.sum(r[:,v]**2),5) for v in [slice(0,4),slice(4,8)]])
        print('full vector SSE vs zero',np.round(z['resid'][:,:,t].sum((0,2))/z['norm'][:,t].sum(),4))
        print('KL retention',np.round(z['func'][:,t-3,:4,0].sum()/z['func'][:,0,:4,0].sum(),5),'pred',np.round(z['forecast'][:,0,t,:4].sum()/z['forecast'][:,0,0,:4].sum(),5))
if __name__=='__main__':
    for d,n in [(2,2),(4,3),(16,10)]:
        a=[]
        for p in sorted(DEV.glob(f'{d}_{n}_*.npz')):
            if not (DEV/(p.stem+'.measure.npy')).exists():
                try:z=dict(np.load(p))
                except Exception:continue
                val=stats(z,z['obs'])
                np.save(DEV/(p.stem+'.measure.npy'),val)
            a.append(np.load(DEV/(p.stem+'.measure.npy'),allow_pickle=True).item())
        if len(a):print('shape',d,n);overview(merge(a))
