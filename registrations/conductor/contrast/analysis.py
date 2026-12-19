"""Scoring independent common-input interventions. Every trial is paired by training start."""
import sys
import numpy as np
from experiment import ROOT,PER,N,HIGH,BUDGETS,METHODS,seal
from types import SimpleNamespace

def load():
    assert seal()==(ROOT/'lock').read_text().strip()
    x=SimpleNamespace()
    def join(stem,k):
        data=[]
        for i in range(N):
            with np.load(ROOT/f'{stem}{i}.npz') as f:
                assert int(f['i'])==i
                data.append(f[k])
        return np.stack(data)
    x.pred,x.cost=join('f','pred').transpose(4,0,1,2,3)
    x.meta=join('f','meta')
    x.w=join('f','weights')[:,0]
    x.ref=join('t','reference')
    x.iid=join('t','full')/(BUDGETS//2880)
    x.spent=join('t','spent')/(x.cost//2880)
    return x

def prep(s):
    s.h=s.ref[:,:,:,0]/(PER//2) # seed,half,arm
    s.p=s.h.mean(1)
    s.g=s.ref[:,:,:,1].sum(1)/PER
    s.l=s.ref[:,:,:,2].sum(1)/PER
    s.flip=s.ref[:,:,:,3].sum(1)/PER
    s.switch=s.g+s.l
    s.va=s.p*(1-s.p)*(PER/(PER-1))
    s.e=s.g-s.l
    s.ve=(s.switch-s.e**2)*(PER/(PER-1))
    s.cov=(s.va+s.va[:,0:1]-s.ve)/2
    s.Vs=s.va+s.va[:,0:1]
    assert np.max(abs(s.e-s.p+s.p[:,0:1]))<1.e-13
    assert np.all((s.ve>=-1.e-13)&(s.switch<=s.flip))
    assert (s.cost[:,:,:6]>0).all() and (s.cost[:,:,:6]<=BUDGETS[None,None,:6,None]).all()
    assert np.all(s.cost[:,HIGH,6:,:][:,:,:,[0,1,3]]<=BUDGETS[None,None,6:,None])
    s.de=s.pred-s.pred[:,0:1]
    s.de[:,:,:,7]=s.pred[:,:,:,7]-s.pred[:,0:1,:,0]
    s.de[:,:,:,8]=s.pred[:,:,:,8]-s.pred[:,0:1,:,1]
    s.de[:,0]=0.0
    s.n=s.cost//2880
    s.n0=np.broadcast_to(s.n[:,0:1],s.n.shape).copy()
    s.n0[:,:,:,7]=s.n[:,0:1,:,0]
    s.n0[:,:,:,8]=s.n[:,0:1,:,1]
    m=s.n
    s.spentdiff=s.spent-s.spent[:,0:1]
    s.spentdiff[:,:,:,7]=s.spent[:,:,:,7]-s.spent[:,0:1,:,0]
    s.spentdiff[:,:,:,8]=s.spent[:,:,:,8]-s.spent[:,0:1,:,1]
    s.paid=s.va[:,:,None,None]/m+s.va[:,0:1,None,None]/s.n0-2*s.cov[:,:,None,None]/np.maximum(m,s.n0)
    return s

class Bootstrap:
    def __init__(self,n,reps=20000):
        k=np.random.default_rng(3410002).integers(n,size=(reps,n))
        self.b=np.vstack([np.ones(n)]+[np.bincount(q,minlength=n) for q in k])/n
        self.res=[]
    def calc(self,x):
        return self.b@np.asarray(x).reshape(len(x),-1)
    def mean(self,x):
        return self.calc(x).mean(1)
    def row(self,name,stat,lo=None,hi=None,show=True):
        q=stat[0]
        a,b=np.quantile(stat[1:],[.025,.975])
        tag=''
        if lo!=None or hi!=None:
            ok=(lo==None or a>lo) and (hi==None or b<hi)
            self.res.append((name,ok))
            tag='PASS' if ok else 'MISS'
        if show:print(tag,name,'%.8g [%.8g, %.8g]'%(q,a,b))
        return q,a,b
    def ratio(self,name,a,b,*bounds):
        return self.row(name,self.mean(a)/self.mean(b),*bounds)

def ridge(x,y):
    z=np.zeros_like(y)
    for q in (np.arange(len(x))%2==0,np.arange(len(x))%2==1):
        a=x[~q]
        X=((x-a.mean(0))/a.std(0).clip(1.e-10)).clip(-6,6)
        v=y[~q].reshape(sum(~q),-1)
        v-=v.mean(0)
        a=X[~q]
        fit=np.linalg.solve(a@a.T+np.eye(len(a))*10,v)
        z[q]=(X[q]@a.T@fit).reshape(z[q].shape)+y[~q].mean(0)
    return z

def losses(s,ids,paired=False,high=False):
    ids=np.atleast_1d(ids)
    span=slice(6,9) if high else slice(0,6)
    cap=BUDGETS[span]
    v=(s.ve if paired else s.va)[:,ids,None]
    y=(s.e if paired else s.p)[:,ids,None]
    yhalf=s.h[:,:,ids]-s.h[:,:,0:1] if paired else s.h[:,:,ids]
    est=(s.de if paired else s.pred)[:,ids,span]
    full=v/(cap//2880)
    emp=s.iid[:,ids,span]-(s.iid[:,0:1,span] if paired else 0)
    spent=(s.spentdiff if paired else s.spent)[:,ids,span]
    other=(s.Vs if paired else s.va)[:,ids,None]/(cap//2880)
    paid=s.paid[:,ids,span] if paired else v[...,None]/s.n[:,ids,span]
    err=est-y[...,None]
    corrected=err**2-v[...,None]/PER
    crosserr=(est-yhalf[:,0,:,None,None])*(est-yhalf[:,1,:,None,None])
    actual=(spent-y[...,None])**2-v[...,None]/PER
    iid=(emp-y)**2-v/PER
    z0=y*y-v/PER
    return SimpleNamespace(cap=cap,full=full,emp=iid,paid=paid,other=other,err=err,M=corrected,cross=crosserr,actual=actual,zero=z0)

def table(t,label,x,primary=()):
    print('group',label,'compare against full cap, independently sampled pair, paid, empirical, half cross, bias')
    base=x.full.mean(1)
    full=base.mean(0)
    primary_risks={}
    def div(z,r=full):
        return np.round(z.mean((0,1))/r,5)
    for j,name in enumerate(METHODS):
        if not np.all(np.isfinite(x.M[...,j])):continue
        col=x.M[...,j]
        print(name,div(col),'ind',div(col,x.other.mean((0,1))),'paid',div(col,x.paid[...,j].mean((0,1))),
              'cross',div(x.cross[...,j]),'emp',div(x.actual[...,j],x.paid[...,j].mean((0,1))),'bias',x.err[...,j].mean((0,1)).round(7))
        if j not in primary:continue
        r=t.calc(col.mean(1))/t.calc(base)
        lo,hi=np.quantile(r[1:],[.025,.975],axis=0)
        se=r[1:].std(0)
        crit=np.quantile(((r[1:]-r[0])/se.clip(1.e-16)).max(1),.95)
        joint=r[0]+crit*se
        print('interval',name,'lower',lo.round(5),'upper',hi.round(5),'max-t upper',joint.round(5))
        primary_risks[j]=[r[0],lo,hi,joint]
    print('iid empirical',div(x.emp),'zero',div(x.zero))
    return primary_risks

def criterion(t,desc,hi,k):
    passed=np.sum(hi<1)
    print(('PASS' if passed>=k else 'MISS'),desc,'upper below 1',passed,'of',len(hi),'required',k)
    t.res.append((desc,passed>=k))

def signs(y,p):
    return .5+.5*np.sign(y)*np.sign(p)

def compare(s,t):
    print('cases',len(s.p),'cap',BUDGETS,'fallback',np.count_nonzero(s.meta[:,3]==0))
    print('mean p',s.p.mean(0),'mean gain',s.g.mean(0),'mean loss',s.l.mean(0),'flips',s.flip.mean(0))
    for key,ids in [('clean',[0]),('noise-002',range(1,5)),('noise-004',range(5,9))]:
        x=losses(s,ids)
        r=table(t,key,x,(0,1))
        criterion(t,'P1 '+key,r[0][2][:4],2 if key=='clean' else 3)
    y=losses(s,range(1,9)).M[:,:,3]
    for j,hi in [(4,.5),(2,.9)]:
        t.ratio('P1 flow / '+METHODS[j]+' 7.2M',y[...,0],y[...,j],None,hi)
    for i in (0,1,5):table(t,'high '+str(i),losses(s,[i],high=True),(0,1))
    for key,ids in [('clean',np.array([0])),('noise',np.arange(1,9))]:
        print('absolute worst at 7.2M',key)
        for j in [0,1,2,3]:
            raw=abs(s.pred[:,ids,3,j]-s.p[:,ids]).mean(1)
            i=raw.argmax()
            print(METHODS[j],i,raw[i],np.quantile(raw,[.5,.75,.9,.99]))
    for k,f in enumerate((.001,.01,.10)):
        a=[9+2*k,10+2*k]
        x=losses(s,a,True)
        r=table(t,'target '+str(f),x,(1,0))
        criterion(t,'P2 rank '+str(f),r[1][2],4)
        if k==0:
            t.ratio('P2 rank / midpoint 7.2M',x.M[:,:,3,1],x.M[:,:,3,2],None,.6)
            t.ratio('P2 rank / iid unpaired 7.2M',x.M[:,:,3,1],x.other[:,:,3],None,.3)
        if k==2:
            criterion(t,'P2 flow .10',r[0][2][:4],2)
        print('MSE/f exact, flow, paired iid',x.M[...,[1,0]].mean((0,1)).T/f,x.full.mean((0,1))/f)
        table(t,'sham '+str(f),losses(s,np.array(a)+6,True),(1,0))
        table(t,'high target '+str(f),losses(s,a,True,True),(1,0))
    allx=losses(s,range(9,15),True)
    t.row('P2 rank − flow MSE at 28.8M',t.mean(allx.M[:,:,5,1]-allx.M[:,:,5,0]),None,0.)
    for key,values in [('flips',s.flip),('switches',s.switch),('abs Δ',abs(s.e))]:
        t.ratio('P3 '+key+' target/sham',values[:,13:15],values[:,19:21],2 if key!='flips' else None,None)
    for k in range(9,21):
        t.row('arm '+str(k)+' signed Δ',t.mean(s.e[:,k]))
        print('shifts +/-/zero',np.sum(s.e[:,k]>0),np.sum(s.e[:,k]<0),np.sum(s.e[:,k]==0),'accuracy changed',s.switch[:,k].mean(),
              'any flip',s.flip[:,k].mean(),'largest',s.e[:,k].min(),s.e[:,k].max())
    z=s.e[:,19:21]-s.e[:,13:15]
    d=s.h[:,:,19:21]-s.h[:,:,13:15]
    pred=s.de[:,19:21]-s.de[:,13:15]
    live=s.meta[:,3,None]
    simple=signs(z,np.ones_like(z))
    exact=signs(z,pred[:,:,3,1])
    t.row('P3 exact 7.2M',t.mean(live*exact)/t.mean(live),.70)
    t.row('P3 exact − target 7.2M',t.mean(live*(exact-simple))/t.mean(live),.04)
    t.row('P3 exact all 7.2M',t.mean(exact))
    t.row('P3 target all',t.mean(simple))
    t.row('P3 independent half agreement',t.mean(signs(d[:,0],d[:,1])))
    for j,key in enumerate(METHODS):
        print('P3',key,'all caps',signs(z[:,:,None],pred[...,j]).mean((0,1)))
    print('P3 iid paired',signs(z[:,:,None],s.iid[:,19:21,:6]-s.iid[:,13:15,:6]).mean((0,1)))
    a=s.meta
    m=np.nan_to_num(a[:,4:],posinf=1.e3)
    for key,v in [('raw |R|',abs(a[:,6])-abs(a[:,7])),('exposure',a[:,10]-a[:,11]),('score',a[:,8]-a[:,9])]:
        t.row('P3 '+key,t.mean(signs(z,v[:,None])))
    for key,h in [('meta',m),('W',np.c_[s.w,m])]:
        p=ridge(h,s.e[:,9:21])
        t.row('P3 ridge '+key,t.mean(signs(z,p[:,10:12]-p[:,4:6])))
        for k in (0,2,4):
            u=p[:,k:k+2]-s.e[:,9+k:11+k]
            start=9+k
            print('ridge',key,k,'MSE corrected',np.mean(u*u-s.ve[:,start:start+2]/PER),'vs rank',allx.M[:,k:k+2,3,1].mean())
    print('fractional match |Rj|, |Rl|, difference, pulse, sham pulse')
    print(np.quantile(np.c_[abs(a[:,6:8]),abs(abs(a[:,6])-abs(a[:,7])),a[:,8:10]],[0,.1,.5,.9,1],axis=0))
    print('decisions',sum(v for k,v in t.res),'of',len(t.res),'misses',[k for k,v in t.res if not v])

if __name__=='__main__':
    if sys.argv[1]=='dev':
        n=12
        r=np.random.default_rng(3410700)
        p=r.integers(0,5,size=(n,2,21,512))
        m=(p==0)
        g=(m&~m[:,:,0:1]).sum(-1)*1024
        l=(~m&m[:,:,0:1]).sum(-1)*1024
        ref=np.stack([m.sum(-1)*1024,g,l,g+l,g+l],-1)
        shape=(n,21,9,9)
        x=SimpleNamespace(ref=ref,pred=r.uniform(.05,.35,size=shape),cost=np.ones(shape)*(BUDGETS[None,None,:,None]-2000),
                iid=r.uniform(.15,.3,size=shape[:-1]),spent=r.uniform(.15,.3,size=shape),meta=r.normal(size=(n,21)),w=r.normal(size=(n,432)))
        x.meta[:,3]=1
        compare(prep(x),Bootstrap(n,250))
    else:
        compare(prep(load()),Bootstrap(N))
