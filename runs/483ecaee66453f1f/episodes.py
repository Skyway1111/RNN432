"""Exploratory replay prompted by the lagL sham and the negative-side premise count."""
import sys

import numpy as np

from model import A,B,C,D,E,K,L,J,ROOT,WORK,WARM,rng,variant,pulse,parallel
from record import events,entries,first,eta,boundary
from stats import row,cond,quantile
from study import load,combine,save,digest

ARMS=('N','dropCross','toL','toK','mirror','mask','maskFreeze','inertia','zeroMC','zeroMA','zeroMD')


def tests(s,t,xy,ordinary):
    stripped,d=variant(s,t,xy,1)
    paths=[ordinary,stripped,*(variant(s,t,xy,k,u)[0] for k,u in [(7,d),(8,d),(6,-d)]),
           *(pulse(s,t,xy,0.,63,k)[0] for k in (1,8,9))]
    for j in (C,A,D):
        r=s.copy()
        r[1,j]=0.
        paths.append(variant(r,t,xy)[0])
    return np.array([first(v[:,0,A]>=0) for v in paths])


def trajectory(index,stage,arm,t,path,xy):
    a,b,c,k,l,j,d,e=path[:,0].T
    active=a<0
    onset,end=entries(active)
    n=len(a)
    pos=np.arange(n)
    valid=active&(d>0)
    bad=active&((b<=0)|(e>=0)|(-a*c>b))
    at=first(valid)
    st=onset[end-onset>=64]
    success=st[0] if len(st) else n
    starts=np.zeros(n,dtype=bool)
    starts[onset]=True
    between=(bad.sum(),(bad&(pos<at)).sum(),(bad&(pos<success)).sum(),bad[starts].sum(),
             active.sum(),(active&(pos<at)).sum(),(active&(pos<success)).sum(),len(onset),
             first(bad)-at if bad.any() and valid.any() else -1,
             (active&(b<=0)).sum(),(active&(e>=0)).sum(),(active&(-a*c>b)).sum())
    rows=[]
    for r,(i,o) in enumerate(zip(onset,end)):
        enough=i+63<n
        count=np.zeros(len(ARMS),dtype=int)
        if enough:
            count[0]=min(o-i,64)
            if arm==0:
                count=tests(path[i],t+i,xy[i:i+63],path[i:i+64])
                assert count[0]==min(o-i,64)
        meta=np.array([index,stage,arm,r+1,t+i,o-i,o==n,enough,first(valid[i:o]),o<=at])
        rows.append(dict(meta=meta,state=path[i].copy(),after=path[min(i+1,n-1)].copy(),keep=count))
    return rows,np.array(between)


def one(job):
    index,seed,t,start,truth,weights=job
    rows=[]
    diagnosis=[]
    for stage in (1,2):
        xy=rng(seed,stage).standard_normal((WARM-t,2,1024))
        lag,d=variant(start,t,xy,4)
        np.testing.assert_array_equal(lag[-1,0],weights[stage-1,3,1])
        pair=[]
        for arm,k in enumerate((0,5)):
            path=variant(start,t,xy,7 if arm else 0,d if arm else None)[0]
            np.testing.assert_array_equal(events(path),truth[stage-1,k])
            np.testing.assert_array_equal(path[[512,-1],0],weights[stage-1,k])
            q,c=trajectory(index,stage,arm,t,path,xy)
            rows.extend(q)
            pair.append(c)
        diagnosis.append(np.array(pair))
    return rows,np.array(diagnosis)


def generate(begin,end):
    v=load(ROOT/'trial.npz')
    s=load(ROOT/'screen.npz')
    jobs=[(i,int(s['seed'][k]),int(s['stop'][k]),s['z'][k],v['ne'][i],v['nw'][i])
          for i,k in enumerate(np.flatnonzero(s['take'])) if begin<=i<end]
    result=parallel(one,jobs)
    out=combine([x for rows,c in result for x in rows])
    out['counts']=np.stack([c for rows,c in result])
    out['seed']=v['seed'][begin:end]
    return out


def pack(chunks):
    data=[load(WORK/f'episode{i}.npz') for i in chunks]
    merged={k:np.concatenate([q[k] for q in data]) for k in data[0]}
    assert np.array_equal(merged['seed'],load(ROOT/'trial.npz')['seed'])
    return merged


def report(data,check=False):
    print('\nExploratory actual episode analysis after seeing P1–8, no new primary endpoints')
    n=len(data['seed'])
    print('Replayed N, lag8, lagL to W on',n,'starts two streams. Digest',digest(data))
    if check:
        part=generate(0,2)
        for name,u in part.items():
            np.testing.assert_array_equal(u,data[name][:len(u)])
        print('Repeat episode replay exact',part['seed'])
    ix,stream,arm,order,age,length,censor,ok,first_d,prior=data['meta'].T
    w,m,v=data['state'].transpose(1,2,0)
    a,b,c,k,l,j,d,e=w
    after=data['after']
    live=ok==1
    win=length>=64
    first_event=order==1
    # Each start is a cluster, including its starts with zero events.
    def count(mask):
        return np.bincount(ix,weights=mask.astype(float),minlength=n)
    def rate(label,out,mask):
        return row(label,count(mask&out),den=count(mask))
    print('Counts bad, before A<0<D, before sustained, at entry, negative, neg before joint,')
    print('neg before sustained, entries, sum offset, bad B, bad E, bad ratio')
    for aa,name in enumerate(('N','lagL')):
        nums=data['counts'][:,:,aa]
        print(name,nums.sum((0,1)))
        offsets=nums[:,:,8]
        quantile('offset first premise violation after first joint (observed)',offsets[offsets!=-1])
        pick=(arm==aa)&live
        print('replayed excursions, with full horizon, feasible sustained, censored short',
              np.sum(arm==aa),pick.sum(),(pick&win).sum(),((arm==aa)&~live).sum())
        for label,g in [('all',pick),('first',pick&first_event),('sustained',pick&win)]:
            print(name,label,'N and entry fractions C>0, D>0, L>1, D*(L-1)<0, favorable mD')
            if g.any():
                print(g.sum(),np.mean(np.stack((c>0,d>0,l>1,d*(l-1)<0,m[D]<0))[:,g],1))
        rate(name+' L>1 on first entrance',l>1,pick&first_event)
        rate(name+' sustain64 on first entrance',win,pick&first_event)
        for label,condn in [('L>1',l>1),('L<=1',l<=1),('D>0',d>0),('D<=0',d<=0),
                            ('C>0',c>0),('C<=0',c<=0),('local reinforces',d*(l-1)<0),
                            ('local rejects',d*(l-1)>=0)]:
            rate(name+' sustain64 | '+label,win,pick&condn)
        quantile(name+' L first',l[pick&first_event])
        quantile(name+' D at sustained entrance',d[pick&win])
        quantile(name+' ordinal at sustained entrance',order[pick&win])
        rate(name+' no positive D yet | sustained',d<=0,pick&win)
        print('joint within sustained episode, median offset and q90')
        q=first_d[pick&win&(first_d<length)]
        if q.size:
            print(len(q),np.quantile(q,[.5,.9]))
    q=np.where(l<=-1,-(np.hypot(1,l)+l),np.where(l<=0,np.hypot(1,l)-np.sqrt(2)+(np.sqrt(2)-1)*l,
               (np.sqrt(2)-1)*(l-1)))/(4*np.sqrt(2*np.pi))
    rate_t=eta(age)
    grad=-d*q+c*np.log(2)/(2*np.pi*b)
    z=np.sqrt((.999*v[A]+.001*grad**2)/(1-.999**(age+1)))+1e-8
    nxt=(1-.001*rate_t)*a-rate_t*(.9*m[A]+.1*grad)/z
    for aa,name in enumerate(('N','lagL')):
        use=(arm==aa)&live
        print(name,'one-step sign accuracy, pred vs observed return, MAE median',
              (np.sign(nxt[use])==np.sign(after[use,0,A])).mean(),(nxt[use]>=0).mean(),
              (after[use,0,A]>=0).mean(),np.median(abs(nxt[use]-after[use,0,A])))
    pick=(arm==0)&live
    actual=data['keep']
    assert np.array_equal(actual[pick,0]==64,win[pick])
    print('Native onset then matched 63 updates. No shift. Intervene at one episode only.')
    print('arm, unchanged initial negatives eligible, through64, wins retained, losses promoted, first return after one')
    for i,name in enumerate(ARMS):
        survives=actual[:,i]==64
        print(name,pick.sum(),(pick&survives).sum(),(pick&win&survives).sum(),
              (pick&~win&survives).sum(),(pick&(actual[:,i]==1)).sum())
        if i:
            row(name+'−N 64 survival, same native entries',
                count(pick&survives)-count(pick&win),den=count(pick))
            rate(name+' retains | N sustained',survives,pick&win)
    frontier=boundary(data['state'][pick],age[pick])
    target=actual[pick,ARMS.index('mask')]==64
    print('Masked native-entry survival vs same closed threshold, no shift. Observed rate, predicted rate, hit')
    for j in (0,1,3):
        rule=frontier[:,j]<0
        print(j,target.mean(),rule.mean(),(target==rule).mean())
    for name,mask in [('C positive',c>0),('C nonpositive',c<=0),('D positive',d>0),('D nonpositive',d<=0)]:
        rate('Dropping own path through64 | '+name,actual[:,ARMS.index('mask')]==64,pick&mask)


if __name__=='__main__':
    arg=sys.argv[1:]
    if arg[0]=='report':
        report(load(ROOT/'episodes.npz'),True)
    elif arg[0]=='pack':
        save(ROOT/'episodes.npz',pack([int(x) for x in arg[1:]]))
    else:
        lo,end=map(int,arg[:2])
        data=generate(lo,end)
        save(WORK/f'episode{lo}.npz',data)
        if '--pilot' in arg:
            report(data)
