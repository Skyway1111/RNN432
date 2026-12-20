"""Recompute the endpoint and uncertainty directly from archived integer counts."""
from pathlib import Path
from functools import cache
import sys
import numpy as np

root=Path(__file__).resolve().parent
B=32768
CENSOR=24064
A=[10240,10752,12288,14336,15360,16384,18432,19456,23552,24576]

def times(h,cap=24576,panel=None):
    g=h[...,:cap//512,:]
    q=(g.sum(axis=-1)>=2*B*3//4) if panel is None else (g[...,panel]>=B*3//4)
    ok=q[...,:-2]&q[...,1:-1]&q[...,2:]
    return (np.concatenate([ok,np.ones((*ok.shape[:-1],1),bool)],axis=-1).argmax(axis=-1)+1)*512

@cache
def draws(n):
    assert n%2==0
    k=n//2
    return np.random.default_rng(5605000+k).multinomial(k,np.ones(k)/k,size=20000)/k

def sample(x):
    x=np.asarray(x,dtype='d')
    return draws(len(x))@((x[::2]+x[1::2])*.5)

def interval(x,scale=1):
    x=np.asarray(x)*scale
    a,b=np.quantile(sample(x),[.025,.975])
    return x.mean(),a,b

def fmt(x,scale=1,digits=2):
    m,l,u=interval(x,scale)
    return f'{m:.{digits}f} [{l:.{digits}f},{u:.{digits}f}]'

def bounds(z,names,threshold):
    m=z.mean(0)
    boot=sample(z)
    se=boot.std(0,ddof=1)
    point=np.quantile(boot,[.025,.975],axis=0)
    q=np.quantile(np.abs((boot-m)/se).max(1),.95)
    print('Primary paired cluster bootstrap 20k, max |standardized centered deviation| cutoff',round(q,6))
    for j,(label,cut) in enumerate(zip(names,threshold)):
        l,h=m[j]-q*se[j],m[j]+q*se[j]
        verdict='supported' if l>cut else 'refuted' if h<cut else 'unresolved'
        print(f'{label:25s} {m[j]:.5f} point [{point[0,j]:.5f},{point[1,j]:.5f}] simultaneous [{l:.5f},{h:.5f}] > {cut} {verdict}')

def primary(h,shift):
    t=times(h)
    f,s,g,b,i=t.T
    q=shift[:,0]-shift[:,2]
    a=h[:,:,15360//512-1].sum(-1)/(B*2)
    u=a[:,0]-a[:,1]
    v=a[:,2]-a[:,3]
    z=np.stack([q,s-f,s-f-b+g,i-f,s-i,u,u-v],axis=1)
    names=['P1 pressure O−B','P2 T O− minus O+','P2 T gain O−B','P3 T I minus O+','P3 T O− minus I','P4 A O+ minus O−','P4 A gain O−B']
    bounds(z,names,[.01,512,256,0,0,0,0])
    print('Individual above/equal/below zero',np.array([(z>0).sum(0),(z==0).sum(0),(z<0).sum(0)]).T.tolist())
    print('Already confirmed by fork',sum(t[:,0]<=9216))
    for cap in [19456,24576]:
        for panel in (None,0,1):
            z=times(h,cap,panel)
            f,s,g,b,i=z.T
            print('T',cap,'panel',panel,'own',fmt(s-f),'wrong',fmt(b-g),'net',fmt(s-f-b+g),
                  'censored',np.sum(z==cap-512,axis=0))

def courses(arms,h,shift):
    t=times(h)
    acc=h.sum(axis=-1)/(B*2)
    print('Arms, n, Q rich-poor on training rows, T [pointwise], median, right censored, percent accuracy by age',A)
    for j,arm in enumerate(arms):
        med=np.median(t[:,j])
        print(f'{arm:<3} {len(t):3} {shift[:,j].mean():+.5f} {fmt(t[:,j],1,1)} {med:5.0f} {(t[:,j]==CENSOR).sum():2}',
              ' '.join(f'{100*x:.2f}' for x in acc[:,j].mean(0)[np.array(A)//512-1]))
    print('T slow−fast, % where + earlier / tied / later, exposure A(+−−) and release A(+−−) pp')
    for j,arm in enumerate(arms):
        if not arm.endswith('+'): continue
        d=t[:,j+1]-t[:,j]
        a=acc[:,j]-acc[:,j+1]
        print(arm[0],fmt(d,1,1),np.round([100*np.mean(f) for f in (d>0,d==0,d<0)],1),
              fmt(a[:,27],100),fmt(a[:,29],100))

def winners(arms,h):
    t=times(h)
    print('Within timed family only',' '.join(arms),'n',len(t),'restricted T ties shared equally')
    best=t==t.min(1,keepdims=True)
    worst=t==t.max(1,keepdims=True)
    print('Oracle mean clipped fastest/slowest',t.min(1).mean(),t.max(1).mean())
    print('order, best/worst credit %, strict best/worst cases, mean clipped distance to best/worst')
    for j,k in enumerate(arms):
        print(k,*[round(100*np.mean(r[:,j]/r.sum(1)),1) for r in (best,worst)],
              *[sum(r[:,j]&(r.sum(1)==1)).item() for r in (best,worst)],
              round(np.mean(t[:,j]-t.min(1)),1),round(np.mean(t.max(1)-t[:,j]),1))

def primary_details(h,shift):
    t=times(h)
    u=h.sum(-1)/(B*2)
    print('P1 own and mismatched contrasts',fmt(shift[:,0],1,5),fmt(shift[:,2],1,5))
    print('O+ vs O− faster/tied/slower',[(t[:,0]<t[:,1]).sum().item(),(t[:,0]==t[:,1]).sum().item(),(t[:,0]>t[:,1]).sum().item()])
    for j,k,name in [(2,0,'B+ minus O+'),(1,3,'O− minus B−'),(4,0,'I minus O+'),(1,4,'O− minus I')]:
        print(name,'T',fmt(t[:,j]-t[:,k],1,1),'release A pp',fmt(u[:,j,29]-u[:,k,29],100))
    print('T difference sensitivity if late events imputed beyond censor. Assumes every missed T within indicated cap')
    for cap in [24576,32768]:
        lower=t
        upper=np.where(t==CENSOR,cap,t)
        print('cap',cap,'T gain range',np.mean(lower[:,1]-upper[:,0]),np.mean(upper[:,1]-lower[:,0]),
              'T gain over wrong range',np.mean(lower[:,1]-upper[:,0]-upper[:,3]+lower[:,2]),
              np.mean(upper[:,1]-lower[:,0]-lower[:,3]+upper[:,2]))
    print('Accuracy contrasts pp, own / mismatched / net, pointwise paired 95%')
    for age in A:
        f,s,g,b,i=u[:,:,age//512-1].T
        print(age,fmt(f-s,100),fmt(g-b,100),fmt(f-s-g+b,100))
    print('Confirmed by age, first T cumulative count in main arm order')
    for age in [10240,12288,14336,15360,16384,18432,19456,23552,24576]:
        print(age,(t+1024<=age).sum(axis=0))
    print('Within-pair signed net time differences',((t[:,1]-t[:,0]-t[:,3]+t[:,2]).reshape(-1,2).mean(1).astype(int)).tolist())

def transfer_scores(path):
    data=np.load(path)
    v=data['q']
    print('Transfer on paired iid evaluation rows. At each pair, label the row with larger frozen virtual residual rich.')
    print('Left to right in percentage points: untreated true q rich−poor on pairs where orders disagree,')
    print('O− minus O+ mean q, then its rich−poor interaction, B− minus B+ same interaction, difference of interactions.')
    print('A positive interaction means + preferentially reduces target pressure on the predicted hard subset.')
    for k,age in enumerate(data['ages']):
        p,m,b,c,n=v[:,k].transpose(1,0,2)
        print(age,fmt(n[:,2],100),fmt(m[:,0]-p[:,0],100),
              fmt(m[:,2]-p[:,2],100),fmt(c[:,2]-b[:,2],100),
              fmt(m[:,2]-p[:,2]-c[:,2]+b[:,2],100))




def decision_scores(path,h):
    data=np.load(path)
    a=data['counts'].astype(float)/B
    f=data['changes'].astype(float)/B
    idx=data['ages']//512-1
    assert np.array_equal(a.sum(3)*B,h[:,:,idx].sum(3).transpose(0,2,1))
    assert np.array_equal(a[:,:,:4:2]-a[:,:,1:4:2],f[:,:,:,1]-f[:,:,:,2])
    print('Exploratory after observing q transfer. Split iid test rows by frozen own forecast, 32768 per half.')
    print('Age, random-order A poor−rich, O+ minus O− A on rich / poor halves, B+ minus B− A on same halves (pp).')
    print('Then percent of all choices flipped O− to O+, newly correct and newly incorrect.')
    for k,t in enumerate(data['ages']):
        baseline=a[:,k,4,1]-a[:,k,4,0]
        diffs=a[:,k,:4:2]-a[:,k,1:4:2]
        print(t,fmt(baseline,100),*(fmt(col,100) for col in diffs.reshape(len(a),4).T),
              np.round(f[:,k,0].mean((0,2))*100,3))

def tangent_scores(path,h):
    v=np.load(path)['stats'].mean(2)
    a=h.sum(-1)/(2*B)
    t=times(h)
    print('Counterfactual at fork. Mean over 32 single steps, pointwise intervals.')
    for j,name in enumerate(('AdamW CE gain ×1e3','unscaled gradient alignment','step difference norm')):
        scale=1000 if j==0 else 1
        u,b=v[:,0,j],v[:,1,j]
        print(name,'own',fmt(u,scale,6),'wrong',fmt(b,scale,6),'net',fmt(u-b,scale,6))
    x=v[:,0,0]-v[:,1,0]
    ys=[a[:,0,k]-a[:,1,k]-a[:,2,k]+a[:,3,k] for k in (20,29)]
    ys.append(t[:,1]-t[:,0]-t[:,3]+t[:,2])
    mean=lambda v:(v[::2]+v[1::2])*.5
    print('Pearson across pairs of net local AdamW CE gain with net 10752 A / 15360 A / restricted T advantage',
          np.round([np.corrcoef(mean(x),mean(y))[0,1] for y in ys],5))

def dose_scores(path,h,s):
    d=np.load(path)['dose'][:,0]
    t=times(h)
    f,g,r,b,i=t.T
    a=h[:,:,29].sum(-1)/(B*2)
    y=np.stack([d,s[:,0]-s[:,2],100*(a[:,0]-a[:,1]-a[:,2]+a[:,3]),g-f-b+r],axis=1)
    y=(y[::2]+y[1::2])*.5
    half=y[:,0]>=np.median(y[:,0])
    print('Independent forecast contrast, realized P1, net release A pp, net T; mean by pair')
    print('Below/above-median forecast groups, descriptive only')
    for flag in (False,True):
        v=y[half==flag]
        print('n',len(v),'pairs',np.round(v.mean(0),6))
    print('Pearson across start pairs [paired bootstrap 95%], pointwise')
    w=draws(len(h))
    for j,k in [(0,1),(0,2),(0,3),(1,2),(1,3)]:
        x,z=y[:,j],y[:,k]
        mx,mz=w@x,w@z
        corr=(w@(x*z)-mx*mz)/np.sqrt((w@(x*x)-mx**2)*(w@(z*z)-mz**2))
        print(j,k,round(np.corrcoef(x,z)[0,1],4),np.round(np.quantile(corr,[.025,.975]),4))

def rival_scores(arms,h):
    t=times(h)
    a=h[:,:,29].sum(-1)/(2*B)
    print('Secondary comparisons in control subset, O contrast minus listed contrast. T and release A pp, pointwise only')
    for j,k in enumerate(arms):
        if j==0 or not k.endswith('+'): continue
        dt=t[:,1]-t[:,0]-t[:,j+1]+t[:,j]
        da=a[:,0]-a[:,1]-a[:,j]+a[:,j+1]
        print(k[0],fmt(dt,1,1),fmt(da,100))

def raw(label,arms,h,shift):
    suffix=' then O+ and B+ pressure shifts' if label=='main' else ''
    print('Raw clocks',label,'(*=right-censored) for',' '.join(arms)+suffix)
    for i,t in enumerate(times(h)):
        r=' '.join(str(x)+('*' if x==CENSOR else '') for x in t)
        print(5600000+i,r,*([f'{shift[i,k]:+.7f}' for k in (0,2)] if label=='main' else []))

def report(path,transfer=None):
    z=np.load(path)
    h=z['main_hits']
    s=z['main_shifts']
    arms=z['main_arms']
    primary(h,s)
    courses(arms,h,s)
    primary_details(h,s)
    winners(arms,h)
    if 'extra_hits' in z:
        m=len(z['extra_hits'])
        a=np.r_[arms,z['extra_arms']]
        counts=np.concatenate([h[:m],z['extra_hits']],axis=1)
        shifts=np.concatenate([s[:m],z['extra_shifts']],axis=1)
        print('Supplementary controls, common first',m)
        courses(a,counts,shifts)
        winners(a,counts)
        rival_scores(a,counts)
    if transfer is not None: transfer_scores(transfer)
    dose=Path(path).with_name("dose.npz")
    if dose.exists(): dose_scores(dose,h,s)
    local=Path(path).with_name("tangent.npz")
    if local.exists(): tangent_scores(local,h)
    checks=Path(path).with_name("choices.npz")
    if checks.exists(): decision_scores(checks,h)
    for key in ('main','extra'):
        if key+'_hits' in z: raw(key,z[key+'_arms'],z[key+'_hits'],z[key+'_shifts'])

if __name__=='__main__':
    report(root/'raw.npz',root/'transfer.npz' if (root/'transfer.npz').exists() else None)
