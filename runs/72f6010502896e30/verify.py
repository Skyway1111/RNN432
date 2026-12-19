"""Replay selected original forecasts and check the joint ratios from factorial moments."""
import csv
import sys
from study import *
import closure
import line
import flow
import refine
import points
import observe
import report
import warning
import pick
import shortlist
from rate import inputs
from conditional_test import rank, gap
from native_clock import count

def designs():
    for k in range(9):
        a=load(ROOT/f'pick{k}.npz')
        np.testing.assert_array_equal(a['sha'],sha(pick.inputs()))
        scores=pick.choose(a['pred'])[0]
        np.testing.assert_array_equal(scores,a['score'])
        seed=a['seed'][scores.argmin()]
        if k<4:
            s=load(ROOT/f'short{k}.npz')
            np.testing.assert_array_equal(s['sha'],sha(shortlist.check_set()))
            start=int(s['center_count'])
            np.testing.assert_array_equal(s['candidate'][start:],a['seed'][np.argsort(scores)[:64]])
            cost=shortlist.decide(s['pred'],start)[0]
            np.testing.assert_array_equal(cost,s['scores'])
            seed=s['candidate'][start+cost.argmin()]
        assert seed==closure.SEEDS[k]

def replay(g,dev):
    weights,a=inputs(g,dev)
    i=0
    w=weights[i]
    for k,B in enumerate(map(int,CAPS)):
        y,c=closure.estimate(unpack(w),B)
        assert y==a['model'][i,k,0,0] and c==a['model'][i,k,0,1]
        z,d=line.estimate(w,B)
        assert z==a['model'][i,k,1,0] and d==a['model'][i,k,1,1]
        y3=flow.estimate(unpack(w),B)[0]
        y4=refine.estimate(unpack(w),B)[0]
        f=w.astype('f')
        finite=[value for mult in (1,2) for value in (points.apply(f,points.grid(k,mult)),
                  points.evaluate_lattice(f,points.lattice(k,mult)))]
        np.testing.assert_allclose([y3,y4,*finite],a['model'][i,k,2:,0],rtol=0,atol=2e-7)
    sel=warning.select(w,[2400360 if dev else 2415000,g,i])
    d,p,q,t,wt,mask,nums,*_=sel
    assert digest(mask=mask,nums=nums,hits=d['hit'],weight=wt)==a['plans'][i]
    cond=load(OUT/f'cond{g}.npz')
    np.testing.assert_array_equal(rank(w,a,i)[0],cond['rank'][i])
    np.testing.assert_array_equal(gap(w,a,i,[2400466 if dev else 2416000,g,i],4 if dev else 16),
                                  cond['gap'][i])
    np.testing.assert_array_equal(warning.truth(w,sel,[2400465 if dev else 2415001,g,i],8 if dev else 32)[0],
                                  cond['warn'][i])
    obs=load(OUT/f'obs{g}.npz')
    hits=observe.truth(w,[2400450 if dev else 2413000,g,i],int(obs['n']))
    np.testing.assert_array_equal(hits,obs['hits'][i])
    print('verified',g,sha(w),hits,y,z,flush=True)

def check_all(dev):
    # Derive the same reference correction from E[H(H-1)] = n(n-1)p^2.
    data=[]
    for g in GROUPS:
        key=(0 if g<12 else 12 if g<15 else 15) if dev else g
        w,a=inputs(key,dev)
        obs,t,d=(load(OUT/f'{tag}{key}.npz') for tag in ('obs','time','cond'))
        hit=obs['hits'].sum(1).astype(float)
        n=int(obs['n'])
        assert n==(1<<16 if dev else 1<<22)
        estimate=a['model'][:,:,:,0]
        assert np.all((estimate>=0)&(estimate<=1.00001))
        B=CAPS[None,:,None]
        paid=a['model'][:,:,:,1]
        assert np.all((paid>0)&(paid<=B*np.array([1]*6+[2,2])))
        np.testing.assert_array_equal(a['W'],obs['W'])
        draws=count(t['clock'],t['rows'])
        np.testing.assert_array_equal(draws,t['matched'])
        V=(hit*(n-hit))/(n*(n-1))
        p2=hit*(hit-1)/(n*(n-1))
        risk=estimate*(estimate-2*hit[:,None,None]/n)+p2[:,None,None]
        data.append((V,risk,draws,d))
    with (OUT/'joint.tsv').open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==108
    error=[]
    for row in rows:
        j=int(row['scale']=='.004')
        k=int(row['level'])
        use=data[j:12:2] if row['suite']=='bases' else data[:1]
        m,c=row['method'],row['relative_to']
        x=y=0.
        for v,r,n,d in use:
            if row['measure']=='risk':
                i=METHODS.index(m)
                x+=r[:,k,i].sum()
                if c=='dense':y+=v.sum()/(CAPS[k]//2880)
                elif c in ('warm32','warm64'):y+=(v/n[:,k,i,int(c=='warm32')]).sum()
                else:y+=r[:,k,METHODS.index(c)].sum()
            elif row['measure']=='conditional':
                x+=d['rank'][:,0,0].sum()
                y+=d['rank'][:,1 if c=='three' else 4,0].sum()
            else:
                x+=d['warn'][:,8,7].sum()
                y+=d['warn'][:,2,7].sum()
        error.append(abs(x/y-float(row['value']))/(1+abs(x/y)))
    print('independent ratios',len(rows),'max scaled error',max(error),flush=True)
    assert max(error)<2.e-7

if __name__=='__main__':
    dev='dev' in sys.argv
    designs()
    for g in ((0,12,15) if dev else (0,1,10,11,12,13,14,15,16)):replay(g,dev)
    check_all(dev)
