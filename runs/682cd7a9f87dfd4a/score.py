"""Independent FP64 evaluation on natural inputs, conditional challenges and terminal edits."""
import sys
from time import monotonic

from scipy.special import ndtr

from analytic import challenge
from spec import *

FID = '''beta b strong j positive a veto best veto10 selected b_adapt e e_adapt closure clean
         accH accS joint openH closedS on9H to9H to10S toMH toMS
         acc CE ties accAL accBH accBL accD acc9 acc10
         dI damageI repairI dH damageH repairH dS damageS repairS
         slopeSelf slopeOther slope'''.split()
SHIFTS = 'base transfer opposite shuffle global unit'.split()
PAIR = 'accH accS both openH closedS acc dH dS dI lossH gainH lossS gainS'.split()


class Panel:
    def __init__(self,n=4096,mode=0,seed=TEST):
        def iid(s):
            return np.random.default_rng(seed+s).normal(size=(n,10))
        self.site = np.random.default_rng(seed).normal(size=(2048,10))
        self.x = np.concatenate([iid(10+i) for i in ((0,1) if not mode else (mode-1,))])
        self.h = challenge(np.concatenate([iid(12+i) for i in ((0,1) if not mode else (mode-1,))]))
        self.s = self.h.copy()
        self.s[:,8:] = self.h[:,[9,8]]
        self.lead = self.h[:,:8].argmax(1)
        self.m8 = self.h[:,:8].max(1)
        self.prev = ndtr(np.maximum.accumulate(np.pad(self.x[:,:9],((0,0),(1,0))),axis=1))
        self.reverse = np.arange(len(self.h)-1,-1,-1)
        top2 = self.x.argsort(1)[:,-2:]
        self.y,top = top2.T
        cm = self.x[:,:8].max(1)
        cs = np.partition(self.x[:,:8],-2,axis=1)[:,-2]
        x9,x10 = self.x[:,8:].T
        A = x10>cm
        B = (~A)&(x10>cs)
        self.masks = [A&(x9<cm),B&(x9>cm),B&(x9<x10),~A&~B,top==8,top==9]
        self.targets = [np.full(len(self.x),9),np.full(len(self.x),8),self.y]


def predict(logits):
    y = logits.argmax(1)
    peak = logits[np.arange(len(y)),y]
    y[(logits>=peak[:,None]).sum(1)>1]=-1
    return y


def closure(x,prev,offset,a):
    if a!=0:
        q = ndtr(-offset/a)
        err = abs(q-prev).mean()
        step = abs(q[:,1:]-np.maximum(q[:,:-1],ndtr(x[:,:-1]))).mean()
        return err if a>0 else 1-err,step
    return np.mean(np.where(offset>0,prev,1-prev)),1.


def model(w,j,P,reference=None):
    a,r,o = unpack(w)
    beta = -r[j,j]
    k = select(w,P.site)[0]
    veto = o[:,j].mean()-o[9,j]
    row = [beta,np.clip(beta,-.5,1.5),beta>.75,j,a[j]>0,a[j],veto,k,np.argmin(o[:,j])==9,
           k==j,np.clip(-r[k,k],-.5,1.5)]
    v = np.zeros((len(P.x),16))
    offsets = np.zeros((*P.x.shape,2))
    pair = [j,k]
    for t,xt in enumerate(P.x.T):
        z = v@r.T
        offsets[:,t] = z[:,pair]
        if t==9:
            old = v
        v = (z+xt[:,None]*a).clip(min=0)
    err,step = closure(P.x,P.prev,offsets[:,:,0],a[j])
    other = err if j==k else closure(P.x,P.prev,offsets[:,:,1],a[k])[0]
    row.extend((err,other,step,err<.03))
    z_iid = v@o.T
    pre_iid = offsets[:,9,0]+P.x[:,9]*a[j]

    h8 = cond(w,P.h[:,:8])
    offset = h8@r.T
    h9 = (offset+P.h[:,8,None]*a).clip(min=0)
    s9 = (offset+P.s[:,8,None]*a).clip(min=0)
    h10 = h9@r.T+P.h[:,9,None]*a
    s10 = s9@r.T+P.s[:,9,None]*a
    pre = (h10[:,j],s10[:,j],pre_iid)
    src = (h9[:,j],s9[:,j],old[:,j])
    z = (h10.clip(min=0)@o.T,s10.clip(min=0)@o.T,z_iid)
    choice = [predict(logit) for logit in z]
    ch,cs,ci = choice
    h,s,i = [c==y for c,y in zip(choice,P.targets)]
    row.extend((h.mean(),s.mean(),(h&s).mean(),(pre[0]>0).mean(),(pre[1]<=0).mean(),
                (src[0]>0).mean(),(ch==8).mean(),(cs==9).mean(),(ch==P.lead).mean(),(cs==P.lead).mean()))
    zz = z_iid-z_iid[np.arange(len(ci)),P.y,None]
    peak = zz.max(1)
    ce = peak+np.log(np.exp(zz-peak[:,None]).sum(1))
    row.extend((i.mean(),ce.mean(),(ci<0).mean(),*[i[mask].mean() for mask in P.masks]))
    if reference is None:
        reference = choice
    for q in [2,0,1]:
        base = reference[q]==P.targets[q]
        hit = choice[q]==P.targets[q]
        row.extend(((reference[q]!=choice[q]).mean(),(base&~hit).mean(),(~base&hit).mean()))
    # Threshold change after replacing x9 by M8. Normalize in aggregate, not at near-zero gaps.
    zero = (offset+P.m8[:,None]*a).clip(min=0)
    d = (h9-zero).mean(0)
    gain = np.mean(P.h[:,8]-P.m8)
    ds = -r[j]*d/((a[j] if abs(a[j])>1e-12 else 1.)*gain)
    row.extend((ds[j],ds.sum()-ds[j],ds.sum()))
    assert len(row)==len(FID) and np.isfinite(row).all()
    return np.asarray(row),choice,(z,pre,src)


def transplant(w,donor,j,P,results):
    _,r,o = unpack(w)
    beta_graft = unpack(donor)[1][j,j]
    delta = beta_graft-r[j,j]
    _,original,(logits,gates,sources) = results
    ans = []
    for name in SHIFTS:
        if name=='global':
            hybrid = w.copy()
            hybrid[16+17*j] = beta_graft
            a,rp,out = unpack(hybrid)
            pre = [cond(hybrid,inputs[:,:9])@rp.T+inputs[:,9,None]*a for inputs in (P.h,P.s,P.x)]
            z = [z0.clip(min=0)@out.T for z0 in pre]
            activated = [vals[:,j]>0 for vals in pre]
        else:
            amount = {'base':0.,'transfer':delta,'opposite':-delta,'unit':-1.-r[j,j],'shuffle':delta}[name]
            z,activated = [],[]
            for prev,logits0,s in zip(gates,logits,sources):
                after = prev+amount*(s[P.reverse] if name=='shuffle' else s)
                change = after.clip(min=0)-prev.clip(min=0)
                z.append(logits0+change[:,None]*o[:,j])
                activated.append(after>0)
        choice = [predict(m) for m in z]
        h,t,i = [c==target for c,target in zip(choice,P.targets)]
        diffs = [(c!=old).mean() for c,old in zip(choice,original)]
        hits = []
        for q in [0,1]:
            before = original[q]==P.targets[q]
            after = choice[q]==P.targets[q]
            hits.extend(((before&~after).mean(),(~before&after).mean()))
        ans.append([h.mean(),t.mean(),(h&t).mean(),activated[0].mean(),(~activated[1]).mean(),
                    i.mean(),*diffs,*hits])
    return np.array(ans)


def evaluate(weights,sites,P,arms,edits=False):
    rows = []
    grafts = []
    for j,ws in zip(sites[:,0],weights):
        ref = model(ws[0],j,P)
        results = [ref[0]]
        extras = {'N':ref}
        for name,w in zip(arms[1:],ws[1:],strict=True):
            v = model(w,j,P,ref[1])
            results.append(v[0])
            if edits and name in ('U','A','V'):
                extras[name] = v
        if edits:
            grafts.append([transplant(ws[arms.index(target)],ws[arms.index(source)],j,P,extras[target])
                           for target,source in [('U','N'),('N','U'),('A','V'),('V','A')]])
        rows.append(results)
    return np.array(rows),np.array(grafts)


def smoke():
    dev = np.load(CACHE/'dev0000.npz')
    start = monotonic()
    data = evaluate(dev['w'][:2,:,-1], dev['sites'][:2], Panel(seed=DEV+300), ARMS,True)
    print('score smoke shapes, digest, time', [a.shape for a in data],digest(*data),monotonic()-start)
    for q,name in enumerate(('U','N','A','V')):
        np.testing.assert_array_equal(data[1][:,q,0,:6],data[0][:,ARMS.index(name)][:,[FID.index(k) for k in
                                     ('accH','accS','joint','openH','closedS','acc')]])
    select_cols = np.array([FID.index(k) for k in ['accH','accS','joint','openH','closedS','acc','e']])
    print('ranges over dev only',np.min(data[0][:,:,select_cols],(0,1)),np.max(data[0][:,:,select_cols],(0,1)))


if __name__=='__main__':
    smoke()
