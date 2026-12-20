import sys
import numpy as np
from scipy.special import ndtr
from panel import NAMES,CLEAN,H,J,C
from law import BASE,D,rng


def avg(a):
    return np.mean(a,axis=tuple(range(2,a.ndim)))


def center(a):
    return a-a.mean(-1,keepdims=True)


def fmt(*args):
    return ' '.join(f'{x:.7g}' for x in args)


def load():
    with np.load(D/'primary.npz') as a:
        return {k:a[k] if a[k].dtype!=np.float32 else a[k].astype(float) for k in a.files}


def boot(x):
    # x [bases, directions, endpoints]
    ix=rng(5668000).integers(0,J,(6,20000,J))
    return sum(v[q].mean(1) for v,q in zip(x,ix))/6


def intervals(num,den):
    a=boot(np.stack([num,den],axis=2))
    good=a[:,1]>0
    ratio=a[good,0]/a[good,1]
    return fmt(num.mean()/den.mean(),*np.quantile(ratio,[.025,.975]))+' dropped '+str((~good).sum())


def law(d):
    x=d['ctx']
    a,b=ndtr(x[...,0]),ndtr(x[...,1])
    return np.stack([b,a-b,1-a],axis=-1)[...,None,:]


def risk(p,y):
    e=p-y
    return e[0]*e[1]


def within(p,y):
    e=center(p-y)
    return (e[0]*e[1]).mean(-1)


def bias2(p,y):
    e=p-y
    return (e[0].sum(-1)*e[1].sum(-1)-(e[0]*e[1]).sum(-1))/(C*(C-1))


def panel(d):
    pi=law(d)
    targets=np.moveaxis(d['count'].astype(float),(2,3),(0,1))/H
    t=(targets*pi).sum(-1)
    y0=t[:,0];y=t[:,1]
    assert np.allclose(pi.sum(-1),1.)
    x,yc=y.mean(-1),y0.mean(-1)
    dy=x-yc
    p={n:(d['p1'+n]*pi).sum(-1) for n in NAMES}
    pc={n:(d['p0'+n]*pi).sum(-1) for n in CLEAN}
    m={n:v.mean(-1) for n,v in p.items()}
    mc={n:v.mean(-1) for n,v in pc.items()}
    e={n:risk(v,x) for n,v in m.items()}
    ec={n:risk(v,yc) for n,v in mc.items()}
    s={n:within(v,y) for n,v in p.items()}
    effect={n:risk(m[n]-mc[n],dy) for n in mc}
    explained=within(0,y)
    unchanged=risk(0,dy)
    var=x.mean(0)-x[0]*x[1]
    print('axes bases example,s0,s1,s2,s3,s4. Edits',6*J,'contexts',6*J*C,
          'physical decisions',6*J*2*2*C*6*3*H)
    print('truth hit clean edited delta rms conditional change, slot variation, nominal half SE upper')
    print(fmt(yc.mean(),x.mean(),dy.mean(),np.sqrt(unchanged.mean()),explained.mean(),(.25/(6*H))**.5))
    # numerical decision margins; positive is support
    rows=[
        ('P1_anchor',e['six'],e['anchor'],.5),
        ('P1_noQ',e['six'],e['no_q'],.85),
        ('P2_full',e['six'],e['full'],1.25),
        ('P2_two',e['six'],e['two'],.90),
        ('P3_scaledPCA',e['six'],e['trace'],.95),
        ('P4_edit',effect['six'],unchanged,.40),
        ('P5_centered',s['six'],explained,.55)]
    signed=np.stack([avg(a*den-num) for _,num,den,a in rows],axis=-1)
    b=boot(signed)
    se=b.std(0,ddof=1);est=signed.mean((0,1))
    k=np.quantile(abs((b-est)/se).max(1),.95)
    print('20k within-base bootstraps over edit+context blocks. max-standardized critical',k)
    print('ratio, descriptive percentile endpoints. Threshold minus observed, weighted by denominator, simultaneous 95%')
    for i,(label,num,den,alpha) in enumerate(rows):
        u=est[i];r=se[i]*k
        print(label,intervals(avg(num),avg(den)),'test <',alpha,fmt(u,u-r,u+r),
              'support' if u>r else ('refute' if u<-r else 'unresolved'))
    print('method MSE context, signed hit bias, RMS, absolute 95th vs measured, centered slot R2, Q-conditional MSE, edit change MSE, clean MSE, model bias², M MAC, ms, risk/nominal iid')
    for name in NAMES:
        price=d['c1'+name]
        obs=m[name]-x.mean(0)
        clock=d['clock'][...,len(CLEAN)+NAMES.index(name),1].sum()*1e3/(6*J*C)
        print(name,fmt(e[name].mean(),obs.mean(),np.sqrt(e[name].mean()),np.quantile(abs(obs),.95),
                    1-s[name].mean()/explained.mean(),risk(p[name],y).mean(),
                    effect[name].mean() if name in effect else np.nan,ec[name].mean() if name in ec else np.nan,
                    bias2(m[name],x).mean(),price.mean()*1.e-6,clock,
                    e[name].mean()/(var/np.maximum(1,np.floor(price/2880))).mean()))
    print('per base: true, predicted six, MSE six,two,four,full,trace,no_q,anchor,shadow, centered R2, edit/zero')
    for i,name in enumerate(BASE):
        print(name,fmt(x[:,i].mean(),m['six'][i].mean(),*[e[k][i].mean() for k in
                 ['six','two','four','full','trace','no_q','anchor','shadow']],
                 1-s['six'][i].mean()/explained[i].mean(),effect['six'][i].mean()/unchanged[i].mean()))
    print('within Q zero-skill MSE, six, wrong slot, clean on edit, slot sign on measured contrasts')
    sign=center(y.mean(0))
    print(fmt(explained.mean(),s['six'].mean(),within(np.roll(p['six'],1,axis=-1),y).mean(),
              within(pc['six'],y).mean(),(center(p['six'])*sign>0).mean()))
    print('weighted band diagnostics band, probability, true, bias, MSE within band vs collapsed Q, conditional centered R2')
    for l in range(3):
        w=pi[...,0,l];v=targets[:,1,...,l]
        for key in ['six','two','full','fixed','top','shadow']:
            f=d['p1'+key][...,l]
            a=(w*risk(f.mean(-1),v.mean(-1))).sum()/w.sum()
            print(l,key,fmt(w.mean(),np.average(v.mean((0,-1)),weights=w),
                  np.average(f.mean(-1)-v.mean((0,-1)),weights=w),a,
                  1-(w*within(f,v)).sum()/(w*within(0,v)).sum()))
    print('prefix free slots before first leader, contexts, MSE six,no_sign,instant,two,linear,full,local_mask,shadow')
    first=d['ctx'][...,3:].min(axis=-1)
    for v in range(7):
        u=(first==v)
        print(v,u.sum(),fmt(*[e[k][u].mean() for k in ['six','no_sign','instant','two','linear','full','local_mask','shadow']]))
    print('Conditional signed intervention, predicted vs measured edit direction on |observed|>.05 (descriptive selection)')
    mask=abs(dy.mean(0))>.05
    switch=np.moveaxis(d['changes'],(2,3),(0,1)).astype(float)/H
    print('true yes to no, no to yes, wrong to wrong different',fmt(*((switch*pi).sum(-1).mean((0,2,3,4,5)))))
    for key in CLEAN:
        change=m[key]-mc[key]
        print(key,fmt(change.mean(),1-effect[key].mean()/unchanged.mean(),(change[mask]*dy.mean(0)[mask]>0).mean(),
                    np.corrcoef(change.mean(-1).ravel(),dy.mean((0,-1)).ravel())[0,1]))
    print('charged MAC setup adjoint reduction recurrent switches readout; states, Gaussian updates, branches, uncertain units')
    for key in ['six','two','four','trace','full','instant','no_q','cheap','shadow']:
        print(key,fmt(*d['work1'+key].mean((0,1))))
    print('context products median/IQR ratio per base sensitivity. six / two, six / trace, six / shadow')
    for name in ['two','trace','shadow']:
        print(name,fmt(*np.quantile(avg(e['six'])/avg(e[name]),[.25,.5,.75])))
    print('reference independent halves RMS difference, clean/edited; P5 variance and explained mean of directional errors')
    print(fmt(*[np.mean((a[0]-a[1])**2)**.5 for a in [yc,x]]))
    print('averaged edit effect and reference per copy. b j true, predicted hit, change, predicted change, six context D, centered slot R2')
    for b in range(6):
        for j in range(J):
            u=(b,j)
            print(b,j,fmt(x[:,b,j].mean(),m['six'][u].mean(),dy[:,b,j].mean(),(m['six']-mc['six'])[u].mean(),
                            e['six'][u].mean(),1-s['six'][u].mean()/explained[u].mean()))
    return y,p,e


if __name__=='__main__':panel(load())
