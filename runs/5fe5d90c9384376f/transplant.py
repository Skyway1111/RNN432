"""Use the predicted switching cell, without selecting on trained weights."""
import numpy as np

from sim import support, load, sites
from geometry import mass, regions, joint, compare
from inference import draws, means, fmt
from analysis import idx,frame
from study import methods


def selector(left,right):
    a,b=sites(left),sites(right)
    change=np.flatnonzero((a[:2]>0)!=(b[:2]>0))
    if len(change)==1: return int(change[0])
    return int(np.argmax((a[:2]-b[:2])**2+.5*(a[2:]-b[2:])**2))


def edits(s,d,j):
    a=d[:2]-s[:2]
    v=(d[8:]-d[6:8])-(s[8:]-s[6:8])
    def place(m,k):
        w=np.zeros(10)
        w[k],w[6+k],w[8+k]=a[m],-v[m]/2,v[m]/2
        return w
    unit=place(j,j)
    length=np.linalg.norm(unit)
    other=place(j,1-j)
    rec=np.zeros(10)
    rec[2:6]=d[2:6]-s[2:6]
    r=np.linalg.norm(rec)
    if r==0:
        scaled=np.zeros(10)
        scaled[2]=length
    else: scaled=rec*(length/r)
    assert abs(length-np.linalg.norm(other))<1.e-12*max(1.,length)
    assert abs(length-np.linalg.norm(scaled))<1.e-12*max(1.,length)
    return {'donor':d,'cell':s+unit,'input':s+np.r_[unit[:2],np.zeros(8)],
            'readout':s+np.r_[np.zeros(6),unit[6:]],'R':s+rec,'other':s+place(1-j,1-j),
            'otherMatched':s+other,'reverse':s-unit,'Rmatched':s+scaled}


def aligned(w):
    a=sites(w)
    return bool((a[:2]*a[2:]<0).all())


def metric(w):
    seq=regions(w)
    q=mass(seq)
    c=q[0,0]+q[1,2]
    return np.array([support(w)==3,c,q[0,2]+q[1,0],c+q[0,1],c+q[1,1],q[:,1].sum()]),seq


def measure(s,d,j,src):
    baseline,base=metric(s)
    dest,_=metric(d)
    ok=aligned(s) and aligned(d)
    if ok and baseline[0]!=dest[0]:
        loc=selector(s,d)
        causal=edits(s,d,loc)
        assert support(causal['cell'])==support(d)
        assert support(causal['R'])==support(s)
        assert support(causal['Rmatched'])==support(s)
    out={'oriented':ok,'Y discordant':baseline[0]!=dest[0],
         'predicted order':dest[0]-baseline[0]==src,'opposite order':dest[0]-baseline[0]==-src,
         'oriented unique correct cell':ok and baseline[0]!=dest[0] and selector(s,d)==j}
    for name,w in edits(s,d,j).items():
        result,post=metric(w)
        out[name]=src*(result[0]-baseline[0])
        out['strict_'+name]=src*(result[1]-baseline[1])
        if name=='cell':
            out.update(dict(zip(['gainWrong','gainAcc0','gainAcc1','gainTie'],result[2:]-baseline[2:])))
            out['wrong_vs_donor']=result[2]-dest[2]
            out['cell size']=np.linalg.norm(w-s)
            change=compare(joint(post,base))
            for z in ['opposite','strictRepair','strictDamage','changed0','resolved','created']:
                out[z]=change[z]
        if name in ('otherMatched','Rmatched','reverse','input','readout','R'):
            out['cell minus '+name]=out['cell']-out[name]
    return out


def report(g,key,tag='train',t=16384,brief=False):
    p=load('pred'+g)
    z=load(tag+g)
    n=len(z['seed'])
    pred=p['snaps'][:n,-1,idx(methods(g,'pred'),key)]
    true=z['snaps'][:,frame(t),idx(methods(g,tag),key)]
    flags=np.zeros(n)
    results=[{},{}]
    for h,(q,row) in enumerate(zip(pred,true)):
        for left,right in [(0,1),(3,2)]:
            if (support(q[left])==3)==(support(q[right])==3): continue
            s,d=(right,left) if support(q[left])==3 else (left,right)
            flags[h]+=1
            j=selector(q[s],q[d])
            for i,src in enumerate([1,-1]):
                target,source=(s,d) if i==0 else (d,s)
                y=measure(row[target],row[source],j,src)
                for k,v in y.items():
                    if k not in results[i]: results[i][k]=np.zeros(n)
                    results[i][k][h]+=v
    print('transplant',tag,g,key,'age',t,'seeds',n,'pairs flagged',int(flags.sum()),'distribution',np.bincount(flags.astype(int),minlength=3))
    if not flags.sum(): return
    bs=draws(n)
    den=bs@flags
    valid=den>0
    print('coverage',flags.mean()/2,'nonempty bootstrap draws',valid.sum())
    for title,stats in zip(['S receives D. Y and strict show gains','D receives S. Y and strict show losses'],results):
        print(title)
        keys=list(stats)
        if brief:
            keys=['predicted order','cell','cell minus otherMatched','R','strict_cell','wrong_vs_donor','gainAcc0']
        x=np.column_stack([stats[k] for k in keys])
        values=(bs@x)[valid]/den[valid,None]
        bounds=np.quantile(values,[.025,.975],axis=0)
        for name,a,q in zip(keys,x.sum(0)/flags.sum(),bounds.T):
            print(f'{name:<33}'+fmt([a,*q]))
        if g=='U':
            means(**{'all starts, cell Y':stats['cell']/2,'all starts, cell strict':stats['strict_cell']/2,
                     'all starts, Δacc0':stats['gainAcc0']/2,'all starts, Δacc1':stats['gainAcc1']/2})


def all_groups():
    for key in 'NLV':
        report(key,key)
        report('U',key,brief=True)
        report(key,key,'rep',32768,brief=True)


if __name__=='__main__':
    all_groups()
