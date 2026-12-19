"""Unseen common panels per start. Strict quartet success and ordinary decisions are separate."""
from spec import *
import torch as t
from experiments.reversal import cases

t.set_num_threads(1)
SCORED = ARMS+('C',)
METRICS = ('R','pair','high','low','accuracy','loss','change','gain','cost','wrong','top1','top2','lower',
           'wrong_to_max','wrong_to_third','wrong_to_last','tie')
PMETRICS = ('changed','wrong','right_change','right_wrong','weight_sse','weight_true',
            'score_sse','score_true','wrong_order','wrong_n')
QUARTETS,IID = 2048,8192


def panels(d,i,repeat=0,device='cpu',dev=False,large=False):
    n = NS[d]
    assert 0<=i<COUNT and repeat in (0,1)
    seed = BASE+3500+(400 if n==3 else 0)+i+800*repeat
    inputs = seed+1600
    if dev:
        assert d==4 and i<32 and not repeat
        seed,inputs = DEV+1600+i,DEV+1400+i
    assert BASE<=min(seed,inputs)<=max(seed,inputs)<BASE+10000
    qcount,icount = (8192,32768) if large else (QUARTETS,IID)
    q = cases(n-1,1,seed,qcount)
    x = np.random.default_rng(inputs).normal(size=(icount,n))
    order = x.argsort(1)
    return tuple(t.as_tensor(a,device=device) for a in
                 (q.prefix,q.suffix[:, :, 0],q.target,q.mass,x,order))


def weights(w,d,device='cpu'):
    return tuple(t.as_tensor(np.ascontiguousarray(p),device=device,dtype=t.double) for p in unpack(w,d))


def scores(w,x,split):
    a,e,o,f = w
    # Split models D apply F one step early, then use E on the final call.
    h = (x[None,:,0,None]*a[:,None]).relu()
    for j in range(1,x.shape[1]):
        mat = e
        if j==x.shape[1]-1:
            mat = f
        if j>=x.shape[1]-2 and split is not None:
            mat = mat.clone()
            mat[split] = e[split] if j==x.shape[1]-1 else f[split]
        h = (t.bmm(h,mat.mT)+x[None,:,j,None]*a[:,None]).relu()
    return t.bmm(h,o.mT)


def quartet(w,panel,split):
    a,e,o,f = w
    x,s,target,mass = panel[:4]
    x = x.flatten(0,1)
    h = (x[None,:,0,None]*a[:,None]).relu()
    for j in range(1,x.shape[1]):
        mat = e
        if j==x.shape[1]-1 and split is not None:
            mat = e.clone()
            mat[split] = f[split]
        h = (t.bmm(h,mat.mT)+x[None,:,j,None]*a[:,None]).relu()
    mat = f
    if split is not None:
        mat = f.clone()
        mat[split] = e[split]
    c = s.shape[-1]
    h = t.bmm(h,mat.mT).view(len(a),2,1,c,-1)+a[:,None,None,None,:]*s[None,None,:,:,None]
    z = t.bmm(h.flatten(1,3).relu(),o.mT).view(len(a),2,2,c,-1)
    chosen = z.gather(-1,target[None,...,None].expand(len(a),-1,-1,-1,-1)).squeeze(-1)
    strict = (z>=chosen[...,None]).sum(-1)==1
    joint = strict.all((1,2))
    pair = (chosen>z.gather(-1,target.flip(0)[None,...,None].expand(len(a),-1,-1,-1,-1)).squeeze(-1)).all((1,2))
    weight = mass.amin(0)
    corner = (strict.double().mean(1)*mass).sum(-1)/mass.sum(-1)
    return (joint*weight).sum(-1)/weight.sum(),(pair*weight).sum(-1)/weight.sum(),*corner.unbind(-1)


def classify(z,order):
    top,second,third = order[:,-1],order[:,-2],order[:,-3]
    pred = z.argmax(-1)
    correct = pred==second
    loss = z.logsumexp(-1)-z.gather(-1,second[None,:,None].expand(len(z),-1,1)).squeeze(-1)
    changed = pred!=pred[:1]
    wrong = changed&~correct&~correct[:1]
    last = z.shape[-1]-1
    rank = (top==last,second==last,(top!=last)&(second!=last))
    rates = [(correct&m).sum(1)/m.double().sum() for m in rank]
    counts = [changed,correct&~correct[:1],~correct&correct[:1],wrong]
    dest = [wrong&(pred==v) for v in (top,third,last)]
    ties = (z==z.amax(-1,keepdim=True)).sum(-1)>1
    return (correct.double().mean(1),loss.mean(1),*[b.double().mean(1) for b in counts],
            *rates,*[b.double().mean(1) for b in dest],ties.double().mean(1))


def combine(w,d):
    # E and F are trained against N's other matrix, C substitutes both without further adaptation.
    c = w[...,ARMS.index('E'),:].copy()
    c[...,-d*d:] = w[...,ARMS.index('F'),-d*d:]
    return np.concatenate((w,c[...,None,:]),axis=-2)


def measure(w,d,panel,split,device='cpu'):
    params = weights(w,d,device)
    z = scores(params,panel[-2],split)
    return t.stack((*quartet(params,panel,split),*classify(z,panel[-1])),-1),z


def assess(proposed,actual,joint,d,panel,device):
    # Conditional on N. Same true label and native prediction for all alternatives.
    f = scores(weights(proposed,d,device),panel[-2],None)
    n,j = actual[0],actual[SCORED.index('J')]
    p = n.argmax(-1)
    target = panel[-1][:,-2]
    y = j.argmax(-1)
    hat = f.argmax(-1)
    valid = (p!=y)&(p!=target)&(y!=target)
    pred = (hat!=p)&(hat!=target)&(p!=target)
    exact = hat==y
    dx = t.as_tensor(proposed-joint[None],device=device,dtype=t.double)
    truth = t.as_tensor(proposed[0]-joint,device=device,dtype=t.double)
    def center(x):
        return x-x.mean(-1,keepdim=True)
    def expand(x):
        return x.expand(len(hat))
    contrast = f.gather(-1,y[None,:,None].expand(len(f),-1,-1))-f.gather(-1,p[None,:,None].expand(len(f),-1,-1))
    contrast = contrast.squeeze(-1)-(n.gather(-1,y[:,None])-n.gather(-1,p[:,None])).squeeze(-1)
    orient = ((contrast>0).double()+.5*(contrast==0))*valid
    return t.stack(((hat!=p).sum(1),pred.sum(1),(exact&(y!=p)).sum(1),(exact&valid).sum(1),
                    dx.square().sum(1),expand(truth.square().sum()),center(f-j).square().sum((1,2)),
                    expand(center(j-n).square().sum()),orient.sum(1),expand(valid.sum())),-1)
