"""How much of the global pair projection's loss is specific to the third order?"""
import sys
from time import process_time
import numpy as np

from energy import dot
from evaluate import avg,paired,show
from forecast import panels
from grids import tables
from intervene import quartets,strict
from model import CACHE,END,NAMES,forward,lookup,norm2,weights
from products import ce,estimate,fmt
from three import addbacks


def raw(mask,a,b):
    return np.divide(np.minimum(a,b),a,out=np.zeros_like(a),where=mask)[:,None]


def endpoints(f,g,h,target):
    q = f-g-h
    hnorm,qnorm = np.sqrt(norm2(h)),np.sqrt(norm2(q))
    v = raw(hnorm>0,hnorm,qnorm)*h
    u = raw(qnorm>0,qnorm,hnorm)*q
    np.testing.assert_allclose(norm2(v),norm2(u),atol=1e-9)
    def acc(logits):
        if target.ndim==1:
            return (logits.argmax(1)==target).astype(float)
        return strict(logits.reshape(*target.shape,10),target)[0].all(0).astype(float)
    out = {k:acc(z) for k,z in (('F',f),('G',g),('add3',g+h),('add4',f-h),
                                ('ma3',g+v),('ma4',g+u),('cut3',f-v),('cut4',f-u))}
    out['rotAdd'] = sum(acc(g+np.roll(h,i,1)) for i in range(10))/10
    out['rotCut'] = sum(acc(f-np.roll(h,i,1)) for i in range(10))/10
    if target.ndim==1:
        out.update(C3=ce(g+h,target),C4=ce(f-h,target),
                   e3=norm2(h)/norm2(f).mean(),e4=norm2(q)/norm2(f).mean(),
                   inner=dot(h,q)/norm2(f).mean(), matched=norm2(u)/norm2(f).mean())
    return out


def report(name,m,stats):
    for tag,v in stats.items():
        mass = m if tag.endswith('R7') else 1
        g,a,b = v['G'],v['add3'],v['F']
        print('order edits',name,tag,show(v,' '.join(v),mass),
              'recovery',fmt(mass*(a-g),mass*(b-g)),'add3-rot',paired(a-v['rotAdd'],mass),
              'matched restore 3-4',paired(v['ma3']-v['ma4'],mass),
              'matched cut penalty 3-4',paired(v['cut4']-v['cut3'],mass),flush=True)


def addback(name,bits,k):
    x = panels(10,32768)
    xx,t,mass = quartets(10,7,8192)
    w = weights(name)
    y = (-x).argsort(1)[:,1]
    inputs = np.vstack([x,xx.reshape(-1,10)])
    start = process_time()
    first = 965000 if k==33 else 965100
    seeds = [first+2*NAMES.index(name)+p for p in range(2)]
    hs,sha = addbacks(w,inputs,seeds,bits,k)
    print('order3',name,'bits',bits,'knots',k,'seeds',seeds,'integral rows',2*120*k**3*2**bits,
          'panel hash',sha,'CPU',process_time()-start,flush=True)
    f = forward(w,inputs)
    g = lookup(tables(10,name,END)['G'],inputs)[1]
    results = {}
    for key,h in hs.items():
        for tag,target,idx in (('iid',y,slice(None,len(x))),('R7',t,slice(len(x),None))):
            z = endpoints(f[idx],g[idx],h[idx],target)
            if tag=='iid':
                z['disagree'] = ((g[idx]+h[idx]).argmax(1)!=(g[idx]+hs['H'][idx]).argmax(1)).astype(float)
                z['diffsq'] = norm2(h[idx]-hs['H'][idx])/norm2(f[idx]).mean()
            results[key+tag] = z
    # Independent direct energy rows and iid evaluation. H pure order 3 implies E||H-D3||² = V3+E||H||²-2E<H,f-G>.
    z = results['Hiid']
    d,_,p = np.load(CACHE/f'v3_{name}.npy').T
    v,se = estimate(p,d)
    den = norm2(f[:len(x)])
    a,b = estimate(norm2(hs['H'][:len(x)])-2*dot(hs['H'][:len(x)],f[:len(x)]-g[:len(x)]),den)
    print('normalized excess vs population order 3',name,'estimate',v+a,'SE',np.hypot(se,b),
          'energy H',z['e3'].mean(),flush=True)
    report(name,mass,results)
    return mass,results


if __name__=='__main__':
    rows = []
    for name in sys.argv[3:]:
        mass,z = addback(name,int(sys.argv[1]),int(sys.argv[2]))
        rows.append(z)
    if len(rows)>1:
        report('equal-model',mass,{key:avg([r[key] for r in rows]) for key in rows[0]})
