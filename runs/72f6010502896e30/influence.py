"""Exploratory reference-only bounds at k8 and sensitivity to one model or base."""
from scipy.stats import beta
from study import *
from report import NAMES,write

def make():
    allg=[(load(OUT/f'forecast{g}.npz'),load(OUT/f'obs{g}.npz'),load(OUT/f'time{g}.npz')) for g in GROUPS]
    nref=int(allg[0][1]['n'])
    count=sum(len(o['hits']) for p,o,t in allg)
    tail=.025/count
    assert count==3008 and all(int(o['n'])==nref for p,o,t in allg)
    groups=[(BASES[g//2],NAMES[g%2+1],[g]) for g in range(12)]
    groups.extend(('bases',NAMES[s+1],range(s,12,2)) for s in range(2))
    groups.extend(('ordinary',NAMES[g-12],[g]) for g in range(12,15))
    groups.extend(('2160041',NAMES[g-14],[g]) for g in range(15,17))
    rows=[]
    for suite,sd,G in groups:
        H=np.concatenate([allg[g][1]['hits'].sum(1) for g in G])
        assert H.min()>0 and H.max()<nref
        lo=beta.ppf(tail,H,nref-H+1)
        hi=beta.ppf(1-tail,H+1,nref-H)
        y=H/nref
        v=y*(1-y)*nref/(nref-1)
        pred=np.concatenate([allg[g][0]['model'][:,8,:,0] for g in G])
        clock=np.concatenate([allg[g][2]['matched'][:,8] for g in G])
        dense=CAPS[8]//2880
        for j,other in [(0,'dense'),(0,'warm32'),(0,'line'),(0,'stagger'),(0,'lattice2'),
                        (1,'dense'),(1,'warm64'),(1,'warm32')]:
            x=pred[:,j]
            loss=(x-y)**2-v/nref
            if other in METHODS:
                z=pred[:,METHODS.index(other)]
                base=(z-y)**2-v/nref
                def diff(p):return (x-z)*(x+z-2*p)
                lower=np.minimum(diff(lo),diff(hi))
            else:
                rows_iid=dense if other=='dense' else clock[:,j,int(other=='warm32')]
                base=v/rows_iid
                def diff(p):return (x-p)**2-p*(1-p)/rows_iid
                lower=diff(np.clip((rows_iid*x+.5)/(rows_iid+1.),lo,hi))
            upper=np.maximum(diff(lo),diff(hi))
            assert np.all(lower<=upper+1.e-15)
            wins=(upper<0).sum();losses=(lower>0).sum()
            def drop(parts):
                a,b=[t.sum()-t.reshape(parts,-1).sum(1) for t in (loss,base)]
                return (a/b).min(),(a/b).max()
            w=int(np.argmax(abs(x-y)))
            u,i=divmod(w,len(allg[G[0]][1]['hits']))
            rows.append((suite,sd,METHODS[j],other,len(H),wins,len(H)-wins-losses,losses,
                         loss.sum()/base.sum(),*drop(len(H)),*(drop(len(G)) if len(G)>1 else (np.nan,np.nan)),
                         G[u],i,x[w]-y[w],min(abs(x[w]-lo[w]),abs(x[w]-hi[w])) if not lo[w]<=x[w]<=hi[w] else 0))
    write(OUT/'influence.tsv',('suite','scale','method','relative_to','n','resolved_wins','unresolved','resolved_losses',
            'ratio','drop_one_min','drop_one_max','drop_base_min','drop_base_max','worst_group','worst_index',
            'signed_error','lower_bound_abs_error'),rows)

if __name__=='__main__':make()
