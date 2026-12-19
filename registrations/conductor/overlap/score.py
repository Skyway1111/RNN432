"""Whole-start uncertainty and comparisons on forecasts and interventions."""
from pressure import HOLD,AGES,METHODS,TAPS,BASE,read,digest,solve,status,eligible
from measure import directions
from two_gate_check import support
from time import process_time
import numpy as np
from pathlib import Path

def planes(w,s):
    a=w[:,:2]; R=w[:,2:6].reshape(-1,2,2); d=w[:,8:]-w[:,6:8]
    v=(R@(a*s).clip(0)[:,:,None])[...,0]
    with np.errstate(divide='ignore',invalid='ignore'):
        q=-(d*v).sum(1)/(d*a).sum(1)
        roots=np.arctan(np.column_stack([-v/a,q]))
    return a,v,d,np.nan_to_num(roots)
def mass(w,r):
    # Insert all possible roots for both the native and modified network.
    out=np.zeros((len(w),6))
    for s in [-1.,1.]:
        a,b,d,u=planes(w,s);A,B,D,U=planes(r,s)
        bounds=np.tile([-np.pi/2,np.arctan(s),np.pi/2],(len(w),1))
        t=np.sort(np.c_[bounds,u,U],axis=1)
        y=np.tan(.5*(t[:,1:]+t[:,:-1]))
        p=np.diff(t)/(2*np.pi)
        def win(x,v,f):
            return np.sign(((x[:,None]*y[:,:,None]+v[:,None]).clip(0)*f[:,None]).sum(2))
        z=win(a,b,d);q=win(A,B,D)
        h=y<s
        for k,mask in enumerate([z==0,((z>0)!=h)&(z!=0),(z>0)!=h,
                                   (z>0)!=(q>0),z!=q,((z>0)==h)&(z!=0)]):
            out[:,k]+=(p*mask).sum(1)
    return out

def endpoints(w,native):
    v=w.reshape(-1,10)
    ok=np.logical_and(*status(v))
    dual=support(v)==3
    width=np.full((len(v),2),-4.)
    z=solve(v[ok])
    width[ok]=z['hi']-z['lo']
    m=mass(v,np.broadcast_to(native,w.shape).reshape(-1,10))
    np.testing.assert_allclose(m[ok][:,[0,1,2,5]],np.array([z['tie'],z['harm'],1-z['first'],z['correct']]).T,atol=2e-14)
    np.testing.assert_allclose(m[:,0]+m[:,1]+m[:,5],1.,atol=2e-14)
    aligned=ok.reshape(w.shape[:-1])
    return width.reshape(w.shape[:-1]+(2,)),np.column_stack([ok,dual,m]).reshape(w.shape[:-1]+(8,))

def cohort(j):
    pre=[];post=[];examples=[];seeds=[];allw=[]
    for i in HOLD:
        a=read(i,j,'pre');b=read(i,j,'post')
        assert b['source']==digest(a)
        allw.append(a['state'][0])
        assert bool(a['valid'])==eligible(a['state'][0])==bool(b['valid'])
        if not a['valid']:continue
        pre.append(a);post.append(b['weights']);seeds.append(i)
        with np.load(BASE/'trial'/f'pressure-{i}.npz') as f:examples.append(f[str(j)])
    dual,proper=status(np.array(allw))
    print('age',AGES[j],'starts',len(allw),'both strict',sum(support(np.array(allw))==3),
          'dual',dual.sum(),'aligned dual',sum(dual&proper),'eligible',len(pre))
    a={k:np.array([d[k] for d in pre]) for k in pre[0]}
    w=a['weights']
    width,m=endpoints(w,w[:,:1])
    print('cut disagreement',np.max(abs(m[...,5:7])),'ties',m[...,2].max())
    assert np.max(abs(m[...,5:7]))<1.e-12
    assert np.max(abs(width[:,[1]]))<1.e-12
    assert np.max(abs(width[:,[0]]*2-width[:,[2]]))<1.e-12
    w=np.array(post)
    raw,m=endpoints(w,w[:,:,:1,:1])
    return np.array(seeds),a,np.array(examples),raw,m

class Test:
    def __init__(self,n,rng):
        self.rep=rng.integers(n,size=(20000,n))
        self.k=np.vstack([np.ones(n),[np.bincount(ix,minlength=n) for ix in self.rep]])/n
        self.n=self.yes=0
    def mean(self,z):
        return self.k@z.reshape(len(z),-1).mean(1)
    def median(self,z):
        return np.r_[np.median(z),np.concatenate([np.median(z[r].reshape(len(r),-1),1) for r in np.array_split(self.rep,10)])]
    def ratio(self,x,y):return self.mean(x)/self.mean(y)
    def corr(self,x,y):
        a,b=self.mean(x),self.mean(y)
        return (self.mean(x*y)-a*b)/np.sqrt((self.mean(x*x)-a*a)*(self.mean(y*y)-b*b))
    def show(self,label,b,lo=None,hi=None):
        L,H=np.quantile(b[1:],[.025,.975]);tag=''
        if lo is not None or hi is not None:
            ok=(lo is None or L>lo) and (hi is None or H<hi)
            tag='PASS' if ok else 'MISS';self.n+=1;self.yes+=int(ok)
        print('%4s %-36s % .8g [% .8g,% .8g]'%(tag,label,b[0],L,H))
def p1(t,late,pre,examples):
    pred,bound,press,sq,small=pre['probe'].transpose(2,0,1)
    assert np.all((1.-press/pred>=-1.e-8)&(1.-press/pred<=bound+1.e-8))
    print('P1 overprediction range',np.round(np.quantile(pred/press-1,[0,.1,.5,.9,1]),7),
          'pressure versus exact radius',small.sum()/press.sum())
    t.show('asymptotic error',t.median(pred/press-1),hi=.015 if late else None)
    t.show('columns near asymptote',t.mean((pred/press-1)<.025),lo=.85 if late else None)
    t.show('effective sample count',t.median(1024*press**2/sq),hi=1.2 if late else None)
    t.show('analytic / measured',t.ratio(press.sum(1),examples[:,0,0,1]),.86 if late else None,1.14 if late else None)
    print('fraction mask then entries signed absolute gradient energy projected gradient energy')
    for k,name in enumerate(['native','reset']):
        g=np.mean(examples[:,k],0)
        print(name,np.c_[g[:,0],g[:,[1,2,4,5]]/g[:1,[1,2,4,5]]].round(7).tolist(),
              'absolute/signed %.6g projection/full %.6g'%(g[0,2]/g[0,1],g[0,5]/g[0,4]))
    f=examples[...,1]
    p=[t.ratio(f[:,k,i],f[:,k,0]) for k in [0,1] for i in [1,2]]
    for label,row,lo,hi in zip(('small native','tie native','small reset','tie reset','change in tilt'),
                              [*p,p[0]-p[1]-p[2]+p[3]],[.8,None,None,.22,.8],[None,.25,.1,None,None]):
        t.show(label,row,lo if late else None,hi if late else None)
def cv(seed,feat,y,offset=True):
    z=np.zeros_like(y)
    X=np.stack([*([np.ones_like(y)] if offset else []),*feat],axis=-1)
    for parity in [0,1]:
        q=seed%2==parity
        v=X[~q].reshape(-1,X.shape[-1])
        c=np.linalg.lstsq(v,y[~q].ravel(),rcond=1e-12)[0]
        z[q]=X[q]@c
    return z
def simple(s,w):
    r=solve(w)
    a,b=r['margin'].T
    disp=r['hi']-r['lo']
    T=[];noise=[]
    for v,(_,m,u) in zip(w,s):
        q,p=directions(v)
        T.append((q[:,p]**2).sum(0))
        noise.append(np.sum(np.sqrt(u[2:6].reshape(2,2)[:,p])*q[:,p]**2,0)/T[-1])
    inv=np.broadcast_to((1/a+1/b)[:,None],disp.shape)
    return disp,inv,np.array(T)**(-1),np.array(noise)**(-1)
def corr(x,y):
    if x.std()<1.e-10:return np.nan
    return np.corrcoef(x.ravel(),y.ravel())[0,1]
def p2(t,late,seed,pre,w):
    stat=pre['state']
    disp,inv,tau,noise=simple(stat,stat[:,0])
    init={};r=[]
    for k,tap in enumerate(TAPS):
        y=w[:,k,1,0]
        a,b,c=pre['pred'][:,:,k].transpose(1,0,2)
        mean=np.broadcast_to(((y.sum()-y.sum(1))/(y.size-2))[:,None],y.shape)
        med=np.array([np.median(np.delete(y,i,0)) for i in range(len(y))])[:,None]+np.zeros_like(y)
        methods={'sat':a,'cube':b,'linear':c,'LOO':mean,'median':med,'zero':0*y,'orig':disp,
            'age':cv(seed,[],y),'origin':cv(seed,[disp],y),'slope':cv(seed,[inv],y),'noise':cv(seed,[noise],y),
            'lognoise':cv(seed,[np.log(noise)],y),'joint':cv(seed,[np.log(i) for i in (inv,tau,noise,disp)],y),
            'ssat':cv(seed,[a],y,False),'scube':cv(seed,[b],y,False),'slin':cv(seed,[c],y,False)}
        print('P2',tap,'observed mean, median, min, max',np.round([np.mean(y),np.median(y),y.min(),y.max()],6))
        print('method mean median mse-rel-zero mae cor cor-between cor-of-diffs')
        for name,v in methods.items():
            print(name,*np.round([v.mean(),np.median(v),np.sum((v-y)**2)/np.sum(y*y),np.mean(abs(v-y)),
                                   corr(v,y),corr(v.mean(1),y.mean(1)),corr(np.diff(v),np.diff(y))],6))
        mse=t.ratio((a-y)**2,y*y)
        if tap==256:
            t.show('sat MSE / zero 256',mse,hi=.05 if late else .22)
            t.show('sat corr 256',t.corr(a,y),lo=.80 if late else .60)
            t.show('sat MAE / LOO 256',t.ratio(abs(a-y),abs(mean-y)),hi=.65 if late else None)
            for name in ['cube','joint','scube','slope','noise','origin','age']:
                t.show('sat − '+name+' MSE 256',t.mean((a-y)**2-(y-methods[name])**2))
            t.show('sat corr within 256',t.corr(np.diff(a),np.diff(y)))
        if tap==1024:t.show('sat MSE / zero 1024',mse,hi=.12 if late else None)
        if tap==4096:
            t.show('sat excess prediction 4096',t.ratio(a,y)-1,.10 if late else .25)
            t.show('sat signed bias 4096',t.mean(a-y))
        r.append(np.stack([y,a,b,mean,disp]))
    return np.stack(r)
def p3(t,late,pre,w,m):
    print('P3 endpoints. Age, displacement, method, per-time mean; (aligned, both, tie, strict wrong, conventional wrong, disagreement, strict change, strict right) +1024 and +4096')
    avg=w.mean(-1)
    for j,arm in enumerate('IZW'):
        for k,tag in enumerate(METHODS):
            print(arm,tag,*np.round(avg[:,:,j,k].mean(0),6),'|',*np.round(m[:,2,j,k].mean(0),6),'|',*np.round(m[:,-1,j,k].mean(0),6))
    normal,remove,invert,double,mom,square,step,reverse,sham,small,tie,rnd=avg[:,2,1].T
    t.show('reset normal 1024',t.mean(normal),.28 if late else None)
    t.show('reset remove 1024',t.mean(remove),-.15 if late else None,.15 if late else None)
    t.show('reset normal − remove 1024',t.mean(normal-remove),.28 if late else .65)
    t.show('reset normal − first 1024',t.mean(normal-mom),.25 if late else None)
    t.show('reset normal − second 1024',t.mean(normal-square),-.08 if late else None,.08 if late else None)
    t.show('reset double − normal 1024',t.mean(double-normal),.035 if late else None)
    t.show('reset sham − invert 1024',t.mean(sham-invert),.5 if late else None)
    d=solve(pre['state'][:,0]);cut=(d['hi']-d['lo']).mean(1).clip(-4,4)
    t.show('intact median width Δ 4096',t.median(avg[:,-1,0,0])-t.median(cut),hi=0. if late else None)
    t.show('intact median change 4096',t.median(avg[:,-1,0,0]-cut))
    t.show('intact normal − remove 4096',t.mean(avg[:,-1,0,0]-avg[:,-1,0,1]),lo=None if late else .15)
    for j,arm in enumerate('IZW'):
        for k,tap in enumerate(TAPS):
            v=avg[:,k,j]
            f=v[:,0]-v[:,1]
            print('dose',arm,tap,'full small tie random',*np.round(np.mean(v[:,0,None]-v[:,[1,9,10,11]],0),7))
            if j==0 and k==2:
                t.show('intact normal − remove 1024',t.mean(f))
                t.show('intact small < tie 1024',t.mean(v[:,10]-v[:,9]),lo=0 if late else None)
                t.show('intact small fraction 1024',t.ratio(v[:,0]-v[:,9],f),lo=.50 if late else None)
                t.show('intact tie fraction 1024',t.ratio(v[:,0]-v[:,10],f),hi=.25 if late else None)
    for j,arm in enumerate('IZW'):
        for k in [0,1,2,4,5,6,7,8,9,10,11]:
            t.show(arm+' accuracy normal − '+METHODS[k], t.mean(m[:,2,j,k,4]-m[:,2,j,0,4]))
def run():
    tic=process_time()
    rng=np.random.default_rng(3300300)
    for j in (0,1):
        seed,pre,e,raw,m=cohort(j)
        late=j==1;t=Test(len(seed),rng)
        w=raw.clip(-4,4)
        print('clip difference',np.mean(abs(w.mean(-1)-raw.mean(-1).clip(-4,4))), 'clipped',np.sum(w!=raw),'bad',int(np.sum(1-m[...,0])))
        p1(t,late,pre,e);forecast=p2(t,late,seed,pre,w);p3(t,late,pre,w,m)
        np.savez(BASE/f'view-{j}.npz',seed=seed,f=forecast,w=w,m=m,pressure=e,pre=pre['state'])
        print('tests',AGES[j],t.yes,t.n,'seconds',process_time()-tic)
if __name__=='__main__':run()
