"""Full Gaussian scores and first sustained preference on the saved grid."""
import numpy as np

from signs import PAIRS, integrate
from stats import other
from train import GRID


def pair(arm):
    return next((k for k in PAIRS if arm[0] in k), 'PQ')


def direction(arm):
    return -1 if arm[0] in 'DZQV' else 1


def values(a):
    out = {}
    for name,x in a.items():
        if x.ndim==3:
            k = PAIRS.index(pair(name))+1
            r = integrate(x,k)
            out[name] = np.stack([r.preference,r.score,*r.accuracy.transpose(2,0,1)],-1)
    return out


def effect(vals, t, k):
    i,j = k
    return (vals[i][:,GRID.index(t)]-vals[j][:,GRID.index(t)])/2


def hit_time(y):
    hit = y>.1
    ok = hit[:,:-1] & hit[:,1:]
    return np.where(ok, GRID[:y.shape[1]-1], 9216).min(1)


def report(a, f, b):
    print('\nExact full Gaussian sign, raw gap and choice')
    actual, future = values(a),values(f)
    h,g,s,m = ('P','H-'),('G+','G-'),('S+','S-'),('M+','M-')
    qr = {key:2*effect(actual,1024,key)[:,0] for key in (h,g,s,m)}
    b.line('P2 G q gap 1024',qr[g],('>',.025))
    b.line('P2 G-S q gap 1024',qr[g]-qr[s],('>',.01))
    b.line('P2 G-M q gap 1024',qr[g]-qr[m],('>',.02))
    b.line('H q gap 1024',qr[h])
    b.line('S q gap 1024',qr[s])
    b.line('M q gap 1024',qr[m])
    b.line('G-H q gap 1024',qr[g]-qr[h])
    for label,k in [('H',h),('G',g),('S',s),('M',m)]:
        gap = 2*effect(actual,1024,k)
        b.line(label+' 1024 raw margin gap',gap[:,1])
        b.line(label+' 1024 P accuracy gap',gap[:,2])
    pq = effect(actual,8192,'PQ')
    nz = effect(actual,8192,'NZ')
    b.line('P3 own minus other 8192',pq[:,2]-pq[:,3],('>',.08))
    b.line('P3 own q 8192',pq[:,0],('>',.10))
    b.line('P3 NZ minus PQ q 8192',nz[:,0]-pq[:,0],('>',.12))
    for key in ('PQ','NZ','LD','UV'):
        s1,s2 = [actual[k][:,GRID.index(8192)] for k in key]
        signs = np.r_[s1[:,0], -s2[:,0]]
        diff = np.r_[s1[:,2]-s1[:,3],s2[:,3]-s2[:,2]]
        b.line(key+' 8192 full accuracy',.5*(s1[:,2]+s2[:,3]))
        b.line(key+' 8192 q',.5*(s1[:,0]-s2[:,0]))
        b.line(key+' 8192 margin',.5*(s1[:,1]-s2[:,1]))
        print(key,'q <=0 / >.10, choice gap <=0 / >.08, out of',len(signs),
              sum(signs<=0),sum(signs>.1),sum(diff<=0),sum(diff>.08))
        print(key,'pooled q min,q25,median,q75,max',*np.round(np.quantile(signs,[0,.25,.5,.75,1]),6))

    print('arm t mean q raw_margin accuracy_target1 accuracy_target2 chooses_A. '
          'PQ for UV, H/G/S/M, repeats. LD/NZ always oriented to first.')
    for t in (0,32,128,512,1024,2048,4096,8192):
        for k,d in actual.items():
            if GRID.index(t)<d.shape[1] and (t or k in 'PLN'):
                print(k,t,*np.round(d[:,GRID.index(t)].mean(0),7))
    print('t signed pair (averaged in both teacher directions) q alpha choice_gap')
    for i,t in enumerate(GRID[:len(actual['P'][0])]):
        row = []
        for k in ('PQ','NZ','LD','UV'):
            q,alpha,ac,bc,_ = effect(actual,t,k).mean(0)
            row += [q,alpha,ac-bc]
        print(t,*np.round(row,6))
    print('onset first of two signed q>.10; right censor 9216')
    for k in ('P','Q'):
        z = direction(k)*actual[k][:,:,0]
        estimate = direction(k)*future[k][:,:,0]
        y, p = map(hit_time,[z,estimate])
        baseline = np.array([np.median(np.delete(y,i)) for i in range(len(y))])
        for name,hits in [('forecast',p),('other-median',baseline)]:
            print(k,name,'n, exact, both censored, observed censored, predicted censored, MAE',
                  len(y),sum(y==hits),sum((y==9216)&(hits==9216)),sum(y==9216),
                  sum(hits==9216),np.mean(abs(y-hits)))
        print(k,'actual/forecast onset in seed order')
        print(' '.join(f'{a}/{v}' for a,v in zip(y,p)))
    print('t contrast q MAE forecast/others, sign correct ignoring nothing (ties .5)')
    for t in (128,512,1024,2048,4096,8192):
        for name,truth,fc in [('PQ','PQ','PQ'), ('H',h,h),('G',g,h)]:
            if name!='PQ' and t>2048:
                continue
            z = 2*effect(actual,t,truth)[:,0]
            p = 2*effect(future,t,fc)[:,0]
            print(t,name,*np.round([abs(z-p).mean(),abs(z-other(z)).mean(),
                                   .5+.5*(np.sign(z)*np.sign(p)).mean()],6))
    print('per-start at t8192. start index, P q, Q q, P alpha, Q alpha, P own, Q own, P other, Q other')
    p,q = actual['P'][:,-1],actual['Q'][:,-1]
    for i,(u,v) in enumerate(zip(p,q)):
        print(i,*np.round([u[0],-v[0],u[1],-v[1],u[2],v[3],u[3],v[2]],7))
    return actual
