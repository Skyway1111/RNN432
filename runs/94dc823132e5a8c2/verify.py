"""Check CE using PyTorch, decisions by affine inequalities and by direct MC."""
import sys
from time import process_time
import torch as th
import torch.nn.functional as F
from scipy.special import ndtr
from common import *

th.set_num_threads(1)

def logits(w,x):
    a,r,o=w.split([16,256,160])
    h=th.zeros((len(x),16),dtype=th.double)
    for value in x.T:
        h=th.relu(F.linear(h,r.view(16,16))+th.outer(value,a))
    return F.linear(h,o.view(10,16))

def hard(w,x):
    a,r,o=unpack(w)
    h=np.zeros((16,len(x)))
    for val in x.T:
        h=(r@h+np.outer(a,val)).clip(min=0)
    return o@h

def inequalities(w,x):
    # Intersect every candidate's winning half-spaces on every fixed gate interval.
    a,r,o=unpack(w)
    h=np.zeros((16,len(x)))
    for val in x.T:
        h=(r@h+np.outer(a,val)).clip(min=0)
    b=(r@h).T
    ids=np.arange(len(x))
    ia,ib=np.argsort(-x,axis=1)[:,:2].T
    m=x[ids,ia,None]
    s=x[ids,ib,None]
    shift=ndtr(s)+ndtr(m)-1
    roots=np.divide(-b,a,out=np.full_like(b,np.inf),where=a!=0)
    knots=np.c_[np.full(len(x),-12.),np.sort(roots.clip(-12.,12.),axis=1),np.full(len(x),12.)]
    left,right=knots[:,:-1],knots[:,1:]
    fire=(b[:,None]+(.5*(left+right))[:,:,None]*a)>0
    u=(fire*b[:,None])@o.T
    v=(fire*a)@o.T
    def win(intercept,slope,lose_ties):
        threshold=np.divide(-intercept,slope,out=np.zeros_like(slope),where=slope!=0)
        lo=np.maximum(left,np.where(slope>0,threshold,-np.inf).max(2))
        hi=np.minimum(right,np.where(slope<0,threshold,np.inf).min(2))
        bad=((slope==0)&((intercept<0)|((intercept==0)&lose_ties))).any(2)
        hi=np.where(bad,lo,np.maximum(lo,hi))
        mass=ndtr(hi)-ndtr(lo)
        low=ndtr(np.minimum(hi,s))-ndtr(np.minimum(lo,s))
        high=ndtr(np.maximum(hi,m))-ndtr(np.maximum(lo,m))
        return high-low+shift*mass,low,mass-low-high,high
    G=0.; A=0.
    for q,target in ((1,ia),(-1,ib),(0,np.full(len(x),9))):
        result=win(u[ids,:,target,None]-u,v[ids,:,target,None]-v,
                   target[:,None,None]>np.arange(10))
        G+=q*.5*result[0].sum()
        A+=result[2+q].sum()
    B=win(u[ids,:,ia,None]-u[ids,:,ib,None],v[ids,:,ia,None]-v[ids,:,ib,None],
          (ia>ib)[:,None,None])[0].sum()
    return np.array([G,A,B])/len(x)

def direct(w,x):
    ids=np.arange(len(x))
    a,b=x[:,:9].argsort()[:,[-1,-2]].T
    s,m=x[ids,b],x[ids,a]
    y=x.argsort()[:,-2]
    f=.5*((x[:,9]>m).astype(float)-(x[:,9]<s)+ndtr(m)+ndtr(s)-1)
    out=[]
    for model in w:
        z=hard(model,x)
        guess=z.argmax(0)
        q=(guess==a).astype(int)-(guess==b)
        binary=np.where(z[a,ids]==z[b,ids],np.where(a<b,1,-1),np.sign(z[a,ids]-z[b,ids]))
        out.append([np.mean(f*q),np.mean(guess==y),np.mean(f*binary)])
    return np.array(out)

def cecheck(s,after,g,arms,t,x,c,n):
    # No calls to the experiment's loss or direction code.
    prior,m,v=map(th.tensor,s)
    def ce(w,b):
        y=th.argsort(b,dim=1,stable=True)[:,-2]
        return F.cross_entropy(logits(w,b),y)
    x,c=th.tensor(x),th.tensor(c)
    w=prior.clone().requires_grad_(True)
    grad,=th.autograd.grad(ce(w,x),w)
    cg,=th.autograd.grad(ce(w,c),w)
    weights=th.tensor(arms)
    native=th.tensor(after[0])
    step=weights-prior
    edit=weights-native
    allce=th.stack([ce(z,x) for z in weights.flatten(0,1)]).reshape(-1,2)
    cc=th.stack([ce(z,c) for z in weights[4]])
    lengths=step.norm(dim=2)
    distance=edit.norm(dim=2)
    return np.array([np.max(np.abs(g-grad.numpy())),(lengths-(native-prior).norm()).abs().max().item(),
                     (distance.max()-distance.min()).item(),(edit@grad).abs().max().item(),
                     th.diff(allce[:n],dim=1).abs().max().item(),(cc[0]-cc[1]).abs().item(),
                     (edit[4]@cg).abs().max().item(),edit[:,:,:16].abs().max().item(),
                     edit[:,:,272:].abs().max().item()])

def derivative_check(w,x):
    from design import rewards,gradient,labels
    v=th.tensor(w,requires_grad=True)
    b=th.tensor(x)
    z=logits(v,b)
    i=th.arange(len(b))
    top,ids=b[:,:9].topk(2,dim=1)
    a,c=ids.T
    y=b.topk(2,dim=1).indices[:,1]
    f=.5*((b[:,9]>top[:,0]).double()-(b[:,9]<top[:,1]).double()
           +th.special.ndtr(top[:,1])+th.special.ndtr(top[:,0])-1)
    vals=[]
    for temp in (.25,1.):
        p=th.softmax(z/temp,dim=1)
        vals.extend([(f*(p[i,a]-p[i,c])).mean(),p[i,y].mean()])
        if temp==.25:
            vals.append((f*th.tanh((z[i,a]-z[i,c])/(2*temp))).mean())
    grad=np.stack([th.autograd.grad(val,v,retain_graph=True)[0].numpy()[R] for val in vals])
    ce=th.autograd.grad(F.cross_entropy(z,y),v)[0].numpy()
    est,ev=rewards(w,x)
    err=np.array([abs(th.stack(vals).detach().numpy()-ev).max(),abs(grad-est).max(),
                  abs(ce-gradient(w,x,labels(x))).max()])
    assert max(err)<1.e-9,err
    return err

def audit(name,mode):
    from design import MATCHED,adam,gradient,labels
    d=load(HOME/f'live_{name}.npz')
    priors=load(HOME/f'prior_{name}.npz')
    t,j,n,_=map(int,d['config'])
    s=load(HOME/'starts.npz')['states'][:,AGES.index(t)].astype(float)
    assert np.all(d['ids']==np.arange(len(s))+FIRST)
    selected=range(len(s)) if mode=='full' else (0,len(s)-1)
    errors=[]; decisions=[]; opt=[]; der=[]
    tally=np.zeros(3,int)
    mc=[]
    tic=process_time()
    for i in selected:
        seq=stream(i,t,j+3).standard_normal((9,1024,10),dtype=np.float32).astype(float)
        xc=stream(i,t,j+6).standard_normal((2048,10))
        errors.append(cecheck(s[i],d['after'][i],d['grad'][i],d['allarms'][i],t,seq[0],xc,MATCHED))
        x=stream(i,t,j+4).standard_normal((n,9))
        # Primary +/- signs, same every prefix. Include dual and late at zero.
        rows=np.vstack([d['allarms'][i,[0,1,4,6]].reshape(-1,432),
                        d['weights'][i,d['taps']==8,:2][0],d['weights'][i,d['taps']==32,:2][0]])
        stored=np.vstack([d['allscore'][i,[0,1,2,3,8,9,12,13],:3],
                          d['trajectory'][i,d['taps']==8,:2,:3][0],d['trajectory'][i,d['taps']==32,:2,:3][0]])
        independent=np.array([inequalities(w,x) for w in rows])
        decisions.append(abs(independent-stored).max(0))
        sg=lambda z:np.sign(z[::2]-z[1::2])
        tally+=(sg(independent)!=sg(stored)).sum(0)
        if i%16==0:
            der.append(derivative_check(s[i,0]+priors['delta'][i],stream(i,t,j+1).standard_normal((2048,10))))
            for a in range(2):
                u=d['after'][i].copy()
                u[0]=d['allarms'][i,0,a]
                for k,b in enumerate(seq[1:],1):
                    u=np.stack(adam(u,gradient(u[0],b,labels(b)),t+k))
                    if k in d['taps']:
                        target=d['weights'][i,d['taps']==k,a][0]
                        opt.append(np.max(abs(u[0]-target)))
        if mode=='full':
            mcx=stream(i,t,j+20).standard_normal((32768,10))
            mc.append(direct(rows,mcx))
        if (i+1)%16==0: print('audit',name,i+1,'CPU',round(process_time()-tic,2))
    report=dict(match=np.array(errors),decisions=np.array(decisions),signerrors=tally,
                optimizer=np.array(opt),derivatives=np.array(der),mc=np.array(mc))
    for k,v in report.items():
        if k!='mc':
            print('max',k,v.max(axis=0))
            assert v.max()<1.e-8
    assert max(report['match'].max(),report['decisions'].max())<1.e-9
    if mode=='full': store(HOME/f'check_{name}.npz',**report)

if __name__=='__main__': audit(*sys.argv[1:])
