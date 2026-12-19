from native_batch import *
from functools import lru_cache

@cache
def boot(n):
    g=np.random.default_rng(865610)
    w=g.integers(n,size=(20000,n))
    return np.vstack([np.ones(n),[np.bincount(r,minlength=n) for r in w]])/n

def band(v):
    q=np.quantile(v[1:],[.025,.975])
    return f'{v[0]:.5f}[{q[0]:.5f},{q[1]:.5f}]'
def hit(x,y):
    return .5+.5*np.sign(x)*np.sign(y)
def sign(x,y,sl):
    return hit(x[:,sl],y[:,sl]).mean(1)
def dot(x,y):
    return np.einsum('ij,ij->i',x,y)
def movement(x,y):
    x2,xy,y2=boot(len(x))@dot(x,x),boot(len(x))@dot(x,y),boot(len(x))@dot(y,y)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.sqrt(x2/y2),xy/np.sqrt(x2*y2),(x2-2*xy+y2)/y2,xy/y2
def read_group(size,group=cohort):
    def collect(tag):
        rows=[dict(np.load(datafile(s,size,tag))) for s in group]
        return {k:np.stack([item[k] for item in rows]) for k in rows[0]}
    base=collect('prefix')
    f=collect('forecast')
    actual=collect('trial')
    for name,d in [('prefix',base),('forecast',f),('trial',actual)]:
        for k,v in d.items():
            print(size,name,k,v.shape,'finite',np.isfinite(v).all(),'sha',sha256(v.tobytes()).hexdigest())
    print('largest step x lambda per age H,K',np.max(f['eta'],axis=0))
    print('cap active in H/K',np.sum(f['eta']>36,axis=0))
    return base['states'],f['pred'],actual['actual'],actual['repeat'][...,0,:]

def split(size,a,f,x):
    d,n=size
    wi,r,wo=slice(0,d),slice(d,d*(d+1)),slice(d*(d+1),None)
    N,D,V,Z,R,C,B,A=a.swapaxes(0,1)
    q=dict(zip(keys,f.swapaxes(0,1)))
    raw=dict(zip(arms,a.swapaxes(0,1)))
    guesses={**raw,'independent':x,**q}
    delta=N-Z
    impulse={'D-C':D-C,'(D-B)/2':.5*(D-B),'N-R/2':.5*(N-R),'V':V,'V-decay':V-q['zero_m'],'M':q['impulse'],'D':D,'-B+C':C-B,'Dhat':q['distill'],'M-diag':q['diag'],'M-scr':q['scramble'],'M-K':q['K'],'N':N,'A-D':A-D}
    direct={'D':(q['distill'],D),'V':(q['inertia'],V),'Z':(q['reset'],Z),'N':(q['full'],N),'R':(q['reverse'],R),'A':(q['repeat_m'],A),'M':(q['impulse'],D-C)}
    return (wi,r,wo),guesses,delta,impulse,direct

def primary(size,data,j,h):
    st,f,y,rep=data
    (_,sl,_),g,m,b,q=split(size,y[:,j,h],f[:,j,h],rep[:,j,h])
    a=boot(len(st))
    def acc(x,y):return a@sign(x,y,sl)
    def norm(x):return movement(x,g['N'])[0]
    s={k:acc(v,g['N']) for k,v in g.items()}
    z={k:acc(v,m) for k,v in b.items()}
    return dict(FD=s['distill'],FDV=s['distill']-s['inertia'],FDI=s['distill']-s['diag'],FDS=s['distill']-s['scramble'],
                D=s['D'],DV=s['D']-s['V'],D_FD=s['D']-s['distill'],fit=acc(*q['D']),FN=s['full'],effect=z['D-C'],
                advantage=z['D-C']-z['V'],M=z['M'],Z=s['Z'],normD=norm(g['D']),normA=norm(g['A']))
def thresholds(big,small):
    expected=dict(FD=.69,FDV=.13,FDI=.10,FDS=.10,D=.69,DV=.13,D_FD=(-.035,.035),fit=.82,FN=.70,effect=.71,advantage=.10,M=.65,Z=.82,normD=(.09,.19),normA=(.65,1.6))
    def check(key,val,goal):
        l,u=goal if isinstance(goal,tuple) else (goal,np.inf)
        low,high=np.quantile(val[1:],[.025,.975])
        print('primary',key,goal,band(val),'PASS' if low>l and high<u else 'MISS')
    for k,goal in expected.items():check(k,big[4096][k],goal)
    for age,ref in ((1024,.12),(4096,.08)):check('age'+str(age),big[age]['D']-big[16384]['D'],ref)
    check('effect1024',big[1024]['effect'],.83)
    check('n3-D',small[4096]['D'],.65)
    check('n3-effect',small[4096]['effect'],.70)
def points(size,data,j,h):
    st,f,y,rep=data
    slices,g,m,b,q=split(size,y[:,j,h],f[:,j,h],rep[:,j,h])
    obs=g['N']
    a=boot(len(st))
    print('size age horizon',size,ages[j],horizons[h],'momentum fraction predicted',round(charge(size[0],ages[j],horizons)[h],6))
    print('all-weight RMS pooled N',np.sqrt((obs**2).mean()),'N-Z',np.sqrt((m**2).mean()),'fraction zero R N,N-Z',*(float(np.mean(v[:,slices[1]]==0)) for v in (obs,m)))
    def compare(target,k,x,v):
        s=np.array([sign(x,v,sl) for sl in slices])
        if horizons[h]==64:
            vals=movement(x,v)
            print(target,k,*[band(a@row) for row in s],*map(band,vals))
        else:
            l,u,t=dot(x,x).mean(),dot(x,v).mean(),dot(v,v).mean()
            print(target,k,*s.mean(1).round(5),round(np.sqrt(l/t),5),round(u/np.sqrt(l*t),5) if l*t else 'NA',round((l-2*u+t)/t,5),round(u/t,5))
    for k,x in g.items():
        if k!='N':compare('natural',k,x,obs)
    for k,x in b.items():compare('N-Z',k,x,m)
    for k,(x,u) in q.items():compare('own',k,x,u)
    for k,alt in [('distill','K'),('distill','low'),('distill','ridge'),('full','fixed'),('D','A'),('D','independent')]:
        diff=sign(g[k],obs,slices[1])-sign(g[alt],obs,slices[1])
        print('paired R signs',k,alt,band(a@diff))
    ans=primary(size,data,j,h)
    if horizons[h]==64:print('age64',size,ages[j],*[k+'='+band(v) for k,v in ans.items()])
    return ans

def main():
    print('Unconditional native, N-Z momentum effect, own. Metric signs input recurrent readout, pooled all-weight RMS ratio, cosine, relative MSE, projection.')
    groups={}
    for size in sizes:
        data=read_group(size)
        rows={}
        for j,age in enumerate(ages):
            for h,t in enumerate(horizons):
                vals=points(size,data,j,h)
                if t==64:rows[age]=vals
        groups[size]=rows
    thresholds(groups[sizes[-1]],groups[sizes[1]])
if __name__=='__main__':main()
