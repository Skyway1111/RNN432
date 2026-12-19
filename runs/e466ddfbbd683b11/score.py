"""One-pass FP64, both complete and independent panels, keeping per-start numerators."""
from functools import lru_cache
from itertools import combinations
from math import comb
import sys
import time

import numpy as np

from cube import Cube,panel,split
from engine import CACHE,ROOT,WIDTHS,width
from study import CORE,N,OTHER,MASKS,ACTIONS,FORECAST,GRID,RELEASE,PANEL,key,load,digest

NAMES='S pair flip acc partner third ties strict ce T abs q demand surplus scale purity rms_miss'.split()
PAIRS='changed gained lost other_error same_wrong same_partner same_third missed sensed both bothS trueS predS'.split()
PARTS='chosen rest offsets support rawT rawD normT normD'.split()
EVAL=2048


@lru_cache(5)
def cases(task,cut=False):
    x=panel(PANEL,2048) if cut else np.vstack([panel(s,EVAL) for s in (1790000,1790001)])
    return Cube(x,task)


class Record:
    def __init__(self, c,w,detail=False):
        z,last,h,q=c.forward(w)
        self.c=c
        self.y=z.argmax(2)
        self.hit=self.y==c.win
        self.m,self.t,self.d,self.l=c.geometry(z)
        strict=(self.m>0)&(self.m/2+self.l>0)
        self.s=strict.all(0)
        self.flip=((self.m[::2]+self.m[1::2])>0).all(0)
        test=self.t>self.d
        assert not np.any((self.s!=test)&(abs(self.t-self.d)>1e-11))
        self.scale=float(np.sqrt(np.mean(self.m**2/6+2*self.l**2/9))) or 1.
        if detail:
            o=split(w)[2]
            self.tc=np.einsum('smd,sm->md',last,c.s)*(o[c.B]-o[c.C])/8
            np.testing.assert_allclose(self.tc.sum(1),self.t,rtol=0,atol=1e-11)
        top=z.max(2)
        ties=(z==top[:,:,None]).sum(2)>1
        partner=self.y==c.alt
        third=self.y==c.A
        demand=self.d.mean()
        t=self.t.mean()
        gap=abs(self.m).mean()
        # The loss at the correct class from its two gaps.
        loss=np.logaddexp(0,np.logaddexp(-self.m,-self.m/2-self.l))
        self.stats=np.array([self.s.mean(),(self.m>0).all(0).mean(),self.flip.mean(),
                             self.hit.mean(),partner.mean(),third.mean(),ties.mean(),strict.mean(),
                             loss.mean(),t,gap,np.sign(self.m).mean(),demand,t-demand,self.scale,
                             t/gap if gap else 0.,np.sqrt(np.mean(np.minimum(0,self.t-self.d)**2))])
        assert len(self.stats)==len(NAMES)
        self.by_panel=np.array([v.reshape(-1,2,EVAL).mean((0,2))
                                for v in (self.s,self.hit,self.flip)]) if len(c.x)==2*EVAL else None

    def order(self):
        return np.array([[self.s[self.c.A==j].mean(),self.flip[self.c.A==j].mean(),
                          self.hit[:,self.c.A==j].mean(),self.t[self.c.A==j].mean(),
                          self.d[self.c.A==j].mean()] for j in range(3)])

    def errors(self):
        return np.array([((self.y==self.c.alt)&~self.hit).mean(),
                         ((self.y==self.c.A)&~self.hit).mean(),(~self.hit).mean()])


def agreement(a,b):
    """a vs b, b defines the actual errors or the unedited reference."""
    c=a.c
    pred=a.y
    truth=b.y
    x=(~b.hit)
    y=(~a.hit)
    return np.array([(pred!=truth).mean(),(a.hit&x).mean(),(y&b.hit).mean(),
                     ((pred!=truth)&x&y).mean(),((pred==truth)&x).mean(),
                     ((pred==truth)&(truth==c.alt)).mean(),((pred==truth)&(truth==c.A)).mean(),
                     x.mean(),y.mean(),(x&y).mean(),(a.s&b.s).mean(),b.s.mean(),a.s.mean()])


def splice(a,b,rows):
    """Endpoint substitutions only. Decompose S(a)-S(b) exactly by averaging all orders."""
    def parts(v):
        u=v.tc[:,rows].sum(1)
        return tuple(x/v.scale for x in (u,v.t-u,v.m-v.t,2*np.minimum(v.l,0)))
    high,low=parts(a),parts(b)
    outcomes=[]
    for i in range(16):
        x,y,r,w=(high[j] if (i>>j)&1 else low[j] for j in range(4))
        outcomes.append(((x+y)+(r+w).min(0)>1e-13).mean())
    contribution=[sum((outcomes[i|1<<j]-outcomes[i])/(4*comb(3,i.bit_count()))
                      for i in range(16) if not i>>j&1) for j in range(4)]
    delta=a.s.mean()-b.s.mean()
    assert abs(sum(contribution)-delta)<1e-9
    for x,y in ((1.,1.),(a.scale,b.scale)):
        by_t=(delta+(a.t/x>b.d/y).mean()-(b.t/y>a.d/x).mean())/2
        contribution.extend((by_t,delta-by_t))
    return np.array(contribution)


def efficacy(a,b,fp,fm):
    """Forecast two endpoints jointly where the actual or predicted answer changes."""
    changed=a.y!=b.y
    pair=(fp.y==a.y)&(fm.y==b.y)
    actual=a.s!=b.s
    return np.array([changed.mean(),(fp.y!=fm.y).mean(),(changed&pair).mean(),
                     actual.mean(),(fp.s!=fm.s).mean(),(actual&(fp.s==a.s)&(fm.s==b.s)).mean()])


def role_table(cut,actual,unrolled,mask):
    v=np.stack([r.tc.mean(0) for r in (cut,actual,unrolled)])
    out=np.vstack([v[:,ix].sum(1) for ix in mask])
    k=mask.shape[1]
    oracle=np.argsort(-v[1],kind='stable')[:k]
    overlap=np.isin(mask,oracle).mean(1)
    # Column 4 adds the upper bound from ranking by the actual final signal.
    return np.column_stack([out,overlap,np.full(len(out),v[1,oracle].sum())])


def score_core(pre,main,i,d):
    c=cases('P')
    q=key(d)
    w=pre[q+'state'][i,0]
    mask=pre[q+'mask'][i]
    f=Record(cases('P',True),w)
    values=pre[q+'values'][i]
    a,r,o=split(w)
    earlier=pre[q+'before'][i]
    out={'cut':f.stats, 'scalar':np.array([min((a>0).mean(),(a<0).mean()),values[-1].mean(),
         np.linalg.norm(values[4]),(4*f.t>f.d).mean(),np.std(values[0]),np.linalg.norm(r),
         min((earlier[0,:d]>0).mean(),(earlier[0,:d]<0).mean())])}
    def keep(name,w,detail=False):
        b=Record(c,w,detail)
        out[name]=b.stats
        return b
    cut=keep('fork',w,True)
    end=keep('actual',main[q+'base'][i,4],True)
    pred=keep('forecast',pre[q+'pred'][i,4],True)
    repeat=keep('repeat',main[q+'repeat'][i])
    out['order']=np.stack([r.order() for r in (cut,pred,end)])
    out['panels']=np.stack([r.by_panel for r in (cut,pred,end)])
    out['roles']=role_table(cut,end,pred,mask)
    out['path']=np.stack([Record(c,m).stats for m in main[q+'base'][i]])
    out['unroll']=np.stack([Record(c,m).stats for m in pre[q+'pred'][i]])
    out['history']=np.stack([Record(c,m).stats for m in earlier])
    out['cutswap']=splice(end,cut,mask[0])
    out['signals']=np.stack([t.tc.mean(0) for t in (cut,pred,end)])
    out['err']=end.errors()
    for name,obj in (('fork',cut),('forecast',pred),('repeat',repeat)):
        out['agr'+name]=agreement(obj,end)
    for arm in ACTIONS:
        refs=[]
        for code in '+-':
            name=arm+code
            row=main[q+name][i]
            if arm in RELEASE:
                out[name+'path']=np.stack([Record(c,m).stats for m in row[[0,1,3]]])
                row=row[2]
            obj=keep(name,row,arm in RELEASE or arm=='v')
            out[name+'base']=agreement(obj,end)
            out[name+'log']=main[q+name+'log'][i]
            refs.append(obj)
        x,y=refs
        out[arm+'switch']=agreement(x,y)
        if arm in RELEASE or arm=='v':
            ix=mask[1 if arm in 'Lv' else 0]
            out[arm+'swap']=splice(x,y,ix)
            out[arm+'rows']=np.array([[z.tc[:,ix].sum(1).mean(),z.t.mean()] for z in (x,y)])
            out[arm+'panels']=np.stack([z.by_panel for z in (x,y)])
        if arm in FORECAST:
            fp,fm=[keep('pred'+arm+code,pre[q+arm+code][i]) for code in '+-']
            out[arm+'predict']=efficacy(x,y,fp,fm)
        if arm=='H':
            ra,rb=[keep('repeat'+code,main[q+'repeat'+code][i]) for code in '+-']
            out['Hreplay']=efficacy(x,y,ra,rb)
    assert all(np.isfinite(v).all() for v in out.values())
    return {q+k:v for k,v in out.items()}


def score_transfer(pre,main,extra,i):
    out={}
    for task in 'PQN':
        c=cases(task)
        for d in WIDTHS:
            q=key(d,task)
            core=d in CORE and task=='P'
            a=main[q+'base'][i,[4,-1]] if core else extra[q+'base'][i]
            pred=pre[q+'pred'][i,4] if core else pre[q+'pred'][i]
            records=[Record(c,t) for t in (pre[q+'state'][i,0],pred,*a)]
            out[q+'curve']=np.stack([r.stats for r in records])
            out[q+'predict']=agreement(records[1],records[2])
            if task=='P' and d!=16:
                out[q+'rate']=Record(c,extra[q+'rate'][i]).stats
            if not core and d in CORE:
                for mode in ('HLW' if task=='N' else 'HL'):
                    vals=[Record(c,extra[q+mode+sign][i]) for sign in '+-']
                    for sign,r in zip('+-',vals):
                        out[q+mode+sign]=r.stats
                    out[q+mode+'switch']=agreement(*vals)
    return out


def evaluate(i,pre,main,extra):
    out={}
    for d in CORE:
        out.update(score_core(pre,main,i,d))
    if i<OTHER:
        out.update(score_transfer(pre,main,extra,i))
    return out


def fixture():
    raw=[]
    for kind in ('prefix','primary','transfer'):
        with np.load(CACHE/('fixture_'+kind+'.npz')) as f:
            raw.append({k:v[None] for k,v in f.items()})
    t=time.process_time()
    v=evaluate(0,*raw)
    print('score fixture',len(v),time.process_time()-t,'CPU s',digest(v))
    np.savez(CACHE/'fixture_score.npz',**v)


def merge():
    rows={}
    for i in range(N):
        with np.load(CACHE/f'score{i}.npz') as f:
            for k,v in f.items():
                rows.setdefault(k,[]).append(v)
                assert len(rows[k])==i+1
    scores={k:np.stack(v) for k,v in rows.items()}
    assert all(len(v) in (N,OTHER) for v in scores.values())
    np.savez_compressed(ROOT/'scores.npz',**scores)
    print('scores',len(scores),digest(scores))


if __name__=='__main__':
    if sys.argv[1]=='pilot':
        fixture()
    elif sys.argv[1]=='merge':
        merge()
    else:
        start,stop=map(int,sys.argv[1:3])
        truth=load('scores') if len(sys.argv)>3 else None
        raw=[load(k) for k in ('prefix','primary','transfer')]
        for i in range(start,stop):
            t=time.process_time()
            values=evaluate(i,*raw)
            if truth is None:
                np.savez(CACHE/f'score{i}.npz',**values)
            else:
                assert set(values)=={k for k,v in truth.items() if len(v)>i}
                for k,v in values.items():
                    np.testing.assert_array_equal(v,truth[k][i])
            print('score',i,len(values),'cpu',round(time.process_time()-t,4),digest(values)[:16],flush=True)
