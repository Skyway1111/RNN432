"""Warm CPU cost of selecting routes and applying them, without evaluating decisions."""
from time import process_time,perf_counter
import numpy as np
from design import Boundary,atom_flux,draw_normals,transport
from engine import draw,evolve,flux
from experiment import N,H,stream,ndtri,qmc
from law import EYE,adjoint,forecast,grid,stats,orient
from run import block,rows


def costs(case):
    w=case['state']
    i=int(case['idx'])
    t=1536
    pair=i%3
    results={}
    def bench(key,fn):
        cpu=process_time(); wall=perf_counter()
        result=fn()
        results[key]=(process_time()-cpu,perf_counter()-wall)
        return result
    def panel(weights,k):
        return stats(weights,grid(stream(2223000,i,t,k),12),1024)
    def rule_a():
        L=forecast(w,t,N+H,panel)
        F=adjoint(L,EYE)
        end=L.w[-1]
        cov=transport(F[:N],L.C[:N])+transport(F[N:],L.C[N:])
        noise=ndtri(qmc.Sobol(64,seed=stream(2223000,i,t,501)).random_base2(5))
        G=np.stack([flux(end+z)[pair] for z in draw_normals(cov,noise[:8])]).mean(0)
        return 2*orient((G+atom_flux(end,cov)[pair])@F[:N])
    def rule_h():
        alt=stats(w[0],grid(stream(2223000,i,t,502),14),4096)
        L=forecast(w,t,N+H,lambda a,b:alt,N+H,freeze=True)
        return 2*orient(adjoint(L,flux(w[0])[pair])[:N])
    def rule_i():
        return 2*orient(-Boundary(w[0]).G[pair])
    for k,name,fn in [(1,'A',rule_a),(13,'H',rule_h),(2,'I',rule_i)]:
        code=bench(name+' choose',fn)
        np.testing.assert_array_equal(np.broadcast_to(code,(N,32)),case['rules'][k])
    def one(pools):
        data=stream(2229500,i,t,0)
        assign=case['rules'][1]*case['coins'][0,:,None] if pools==2 else None
        route=evolve(w,t,draw(data,N,pools),assign)
        return evolve(route,t+N,draw(data,H))
    bench('N train',lambda:one(1))
    bench('A train',lambda:one(2))
    return results


if __name__=='__main__':
    sample=rows(block('primary','forecast',0))
    costs(sample[-1])
    measurements=[costs(p) for p in sample[:12]]
    print('Warm one-trajectory ms. First 12 primary starts, generation included, one thread.')
    for key in measurements[0]:
        v=np.array([r[key] for r in measurements])*1000
        print(key,'CPU p10/50/90',np.quantile(v[:,0],[.1,.5,.9]),'wall',np.quantile(v[:,1],[.1,.5,.9]))
