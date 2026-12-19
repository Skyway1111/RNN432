from measure import *
from az import response
def forecast(s,age,stops,scheme='sat'):
    # Freeze all but the two overlap coordinates and their contribution to momentum.
    # Batch-mean second moments decay, Adam epsilon and learning rate are the ordinary values.
    w,m,v=s
    q=solve(w[None])
    c=q['cut'][0]; A,B=q['margin'][0]
    T,order=directions(w)
    T=T[:,order]
    v=v[2:6].reshape(2,2)[:,order]
    v=v/(1-.999**age)
    m=m[2:6].reshape(2,2)[:,order]
    tt=(T*T).sum(0)
    p=np.sum(T*T/(np.sqrt(v)+1.e-8),0)/(tt*tt)
    K=(3*zeta(3)/(8*np.pi))*(B*B/A+A*A/B)/(A+B)**2
    F=np.log(2)/(2*np.pi*(1+c*c))*(1/A+1/B)
    L=K/F
    tau=np.cumsum(response.rates(2,age,max(stops)))[np.array(stops)-1,None]*p
    h=0*tau
    if scheme=='linear':
        h=F*tau
    if scheme=='cube':
        h=(3*K*tau)**(1/3)
    if scheme=='sat':
        h=2*np.sqrt(L)*np.sinh(np.arcsinh(1.5*K*tau/L**1.5)/3)
    return h*(1/A+1/B)
def demo():
    from pilot import run,tiny,Path
    times=[64,256,1024,2048,4096]
    for age in [2048,8192]:
        w=np.load(Path(__file__).parent/f'pilot{age}.npy')
        a=w[:,1:,8].reshape(-1,10)
        z=solve(a); val=(z['hi']-z['lo']).reshape(len(w),len(times),2)
        selected=[]
        for seed in range(885800,885832):
            start=np.zeros((1,3,10));start[0,0]=tiny.initial(seed)
            r=np.random.default_rng([seed,20])
            for age0 in range(0,age,512):run(start,age0,r.normal(size=(512,2,1024)),[0])
            p=start[0,0]
            if not all(b[0] for b in status(p[None])) or len(list(parameters(p)))<2:continue
            selected.append(start[0])
        np.testing.assert_equal(np.array(selected)[:,0],w[:,0,0])
        print('age',age,'median actual',np.median(val,(0,2)))
        for schem in ['cube','sat','linear']:
            pred=np.array([forecast(s,age,times,schem) for s in selected])
            corr=np.array([np.corrcoef(a.ravel(),b.ravel())[0,1] for a,b in zip(pred.transpose(1,0,2),val.transpose(1,0,2))])
            print(schem,'median',np.median(pred,(0,2)).round(4),'MAE',np.mean(abs(pred-val),(0,2)).round(4),'gain vs zero', (1-np.sum((pred-val)**2,(0,2))/np.sum(val**2,(0,2))).round(4),'corr',corr.round(4))
if __name__=='__main__':demo()
