"""Independent audit of the evidence. No model or threshold refits."""
import numpy as np
import torch

from az import zoo
from az.model import W,integer_logits
from check import labels
from cube import Cube,split,panel
from crossing import sample,case,inputs,truth,record
from engine import SIGNS
from study import CORE,SEED,key,digest,load,FORK,END,calib
import acute


def stock(d,pre,i=0):
    # Independent Torch training on the identical row stream, ordinary and +/- H from own fork.
    from copy import deepcopy
    data=np.random.default_rng(SEED+i+1000).standard_normal((END,1024,3),dtype=np.float32)
    x=torch.from_numpy(data)
    net=zoo.initialize(SEED+i,(d,3))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.001,foreach=False)
    schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda t:min(1.,t/16384)*max(.01,.01**(2*t/2**20)))
    arms={'base':(net,optimizer,schedule)}
    q=key(d)
    mask=pre[q+'mask'][i,0].astype(int)
    cue=calib('P','H')
    credit={}
    def derivative(net,t):
        group=cue[(t-FORK)//16]
        c=torch.tensor(group[:3].T)
        y,alt=labels(c.numpy(),'P')
        with torch.no_grad():
            _,h=net[0](c[:,:2,None])
        p,r,o=net.parameters()
        raw=torch.relu(h[0]@r.T+c[:,2,None]*p.T)@o.T
        i=np.arange(len(c))
        g,=torch.autograd.grad((raw[i,y]-raw[i,alt]).mean(),r)
        return g[mask].double()
    for t in range(END):
        y=torch.tensor(labels(data[t],'P')[0])
        if t==FORK:
            at_fork=zoo.flat(net)
            for k in ('H+','H-'):
                arms[k]=deepcopy(arms['base'])
        for arm,state in arms.items():
            w=state[0][0].weight_hh_l0
            prev=w.detach().clone()
            if arm!='base' and t%16==0:
                credit[arm]=derivative(state[0],t)
            zoo.update(state,x[t],y)
            with torch.no_grad():
                u=(w-prev).double()
                if arm=='base':
                    dose=u.norm()*.5
                else:
                    a=u[mask]
                    g=credit[arm]
                    v=g-a*((a*g).sum()/(a*a).sum())
                    assert v.norm()>1e-10
                    w[mask]+=v/v.norm()*(dose if arm=='H+' else -dose)
    return np.stack([at_fork]+[zoo.flat(s[0]) for s in arms.values()]).astype(np.float32)


def contrast(d,pre,main):
    q=key(d)
    rows=stock(d,pre)
    print('d',d,'Torch t2048 max abs weight delta',abs(rows[0]-pre[q+'state'][0,0]).max())
    c=Cube(np.vstack([panel(s,2048) for s in (1790000,1790001)]),'P')
    for arm,weight in zip(('base','H+','H-'),rows[1:]):
        tr=weight.astype(float)
        orig=main[q+arm][0,4 if arm=='base' else 2]
        tx,ty,ts=c.measure(c.forward(tr)[0])
        ox,oy,os=c.measure(c.forward(orig)[0])
        print('independent stock d',d,arm,'W relL2',np.linalg.norm(tr-orig)/np.linalg.norm(orig),
              'agreement',(ty==oy).mean(),'native / stock S',os.mean(),ts.mean(),
              'native / stock accuracy',ox['acc'],tx['acc'])


def certificates(main,extra):
    # First eligible start in each width, first group in order, holes reported.
    c=Cube(np.vstack([panel(s,2048) for s in (1790000,1790001)]),'P')
    for i,w in enumerate(extra['P4_base'][:,1]):
        ok=c.measure(c.forward(w)[0])[2]
        if ok.any():
            v=np.rint(c.x[ok][0]*10**8).astype(np.int64)
            x=SIGNS*v
            z,divisor=integer_logits(W(*split(w)),x)
            y=truth(x,'P')
            margin=min(r[k]-max(r[j] for j in range(3) if j!=k) for r,k in zip(z,y))
            assert margin>0
            print('Rare width 4 P strict8 at 8192, seed',SEED+i,'hits',int(ok.sum()),
                  'base /1e8',v.tolist(),'min numerator',margin,'denominator',divisor*10**8)
    for d in (4,6,8,10,12,16):
        wgt=main[key(d)+'base'][:,4] if d in CORE else extra[key(d)+'base'][:,0]
        found=False
        for i,w in enumerate(wgt):
            for j in (0,1):
                u=sample(1024)
                mask=case(w,j,u,'P')[1]
                if not mask.any():
                    continue
                k=np.flatnonzero(mask)[0]
                rounded=np.rint(u[k:k+1]*10**8).astype(np.int64)
                rows=inputs(rounded,j).astype(np.int64)
                want=truth(rows,'P')
                z,divisor=integer_logits(W(*split(w)),rows)
                margin=np.array([r[y]-max(r[m] for m in range(3) if m!=y) for r,y in zip(z,want)])
                assert min(margin)>0
                print('integer strict16 P seed',SEED+i,'width',d,'j',j,'(u,h,v,l)/1e8',
                      rounded[0].tolist(),'answers',want.tolist())
                print('min margin numerator',min(margin),'divisor',divisor*10**8,
                      'approx',min(margin)/(divisor*10**8))
                found=True
                break
            if found:
                break
        if not found:
            print('integer strict16 none sampled d',d,'no nonexistence claim')


def static(pre,main,extra):
    from score import cases,NAMES,Record
    worst=0.
    for t in 'PQN':
        for d in (4,6,8,10,12,16):
            train=t=='P' and d in CORE
            source=main if train else extra
            w=source[key(d,t)+'base'][0,4 if train else 0]
            c=cases(t)
            record=Record(c,w)
            net=zoo.initialize(SEED,(d,3)).double()
            torch.nn.utils.vector_to_parameters(torch.tensor(w,dtype=torch.float64),net.parameters())
            x=(c.x*SIGNS[:,None]).reshape(-1,3)
            y,z=labels(x,t)
            i=np.arange(len(y))
            with torch.no_grad():
                _,h=net[0](torch.tensor(x)[:,:,None])
                logits=net[1](h[0])
                loss=torch.nn.functional.cross_entropy(logits,torch.tensor(y)).item()
                a=logits.numpy()
            pred=a.argmax(1)
            np.testing.assert_array_equal(pred,record.y.ravel())
            full=(a[i,y]>a[i,z])&(a[i,y]>a[i,3-y-z])
            np.testing.assert_array_equal(full.reshape(8,-1).all(0),record.s)
            worst=max(worst,abs(loss-record.stats[NAMES.index('ce')]))
    assert worst<1e-10
    print('Independent Torch FP64 forward all 18 settings, 32768 examples each. Exact choices and S, worst CE gap',worst)


def bootstrap_check():
    import report
    rnd=np.random.default_rng(1791010)
    x=rnd.normal(size=24)
    y=rnd.normal(size=24)
    b=report.Boot(len(x),1791011)
    loo=b.loo(x,y)
    half=b.halves(x,y)
    for j,w in enumerate(b.w[:10].astype(int)):
        ii=np.repeat(np.arange(len(x)),w)
        pred=[]
        for i in ii:
            sub=ii[ii!=i]
            a=np.column_stack([np.ones(len(sub)),x[sub]])
            beta=np.linalg.lstsq(a,y[sub],rcond=None)[0]
            pred.append(beta[0]+beta[1]*x[i])
        np.testing.assert_allclose(loo[j],np.mean((y[ii]-pred)**2),rtol=1e-13)
        sorted_y=y[ii[np.argsort(x[ii])]]
        np.testing.assert_allclose(half[j],sorted_y[12:].mean()-sorted_y[:12].mean(),atol=1e-13)
    print('Weighted LOO bootstrap and halves checked against independent delete-all fits.')


def run():
    pre,main,extra=[load(k) for k in ('prefix','primary','transfer')]
    for k,v in zip(('prefix','primary','transfer'),(pre,main,extra)):
        print(k,len(v),digest(v))
    static(pre,main,extra)
    restored=record(pre,main,extra,0,True)
    exact=load('cross')
    for k,v in restored.items():
        np.testing.assert_array_equal(v,exact[k][0])
    print('Strict16 first start including curvature identities exact.',digest(exact))
    acute0=acute.audit(pre,main,1)
    exact=load('acute')
    for k,v in acute0.items():
        np.testing.assert_array_equal(v,exact[k][:len(v)])
    print('First-start acute edits and reciprocal symmetry replay exact.',digest(exact))
    bootstrap_check()
    certificates(main,extra)
    for d in CORE:
        contrast(d,pre,main)


if __name__=='__main__':
    run()

