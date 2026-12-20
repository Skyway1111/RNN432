"""Finite population design error after averaging both orientations of a near tie."""
import numpy as np
import itertools
from pathlib import Path

d=Path(__file__).parent
names=['example']+[f's{i}' for i in range(5)]
mass=np.array([2/3,1/3])
def load():
    cells=[]; refs=[]
    for name in names:
        f=np.load(d/f'f-{name}.npz')
        g=f['cells'][1:,:,:,:,3]
        np.testing.assert_allclose(g.reshape(2,2,720,4,2).mean(2).transpose(0,2,3,1)@mass,f['p'][1:,:,:,3],atol=3e-14)
        cells.extend(g)
        y=np.load(d/f'y-{name}.npy')
        refs.extend((y[:,1:,1]/y[:,1:,0]).T)
    return np.array(cells),np.array(refs)

def design():
    ids={p:i for i,p in enumerate(itertools.permutations(range(10),3))}
    rr=[]; const=[]; tied=[]
    for a,b in itertools.combinations(range(1,10),2):
        for c in range(10):
            i=(a+c)%10;j=(b+c)%10
            const.append(np.eye(10)[c]);tied.append(np.eye(10)[i]+np.eye(10)[j])
            rr.append([[ids[c,i,j],ids[c,j,i]],[720+ids[i,j,c],720+ids[j,i,c]]])
    r=np.array(rr).transpose(1,0,2)
    np.testing.assert_array_equal(np.sort(r.ravel()),np.arange(1440))
    R=np.hstack([const,tied])
    np.testing.assert_array_equal(R.reshape(36,10,20).sum(1), np.tile(np.repeat([1.,2.],10),(36,1)))
    return r,R

def main():
    cells,y=load()
    r,R=design()
    # start, tie side, unordered pair, knot rule, rival
    g=cells[:,r].mean(3)
    got=np.einsum('u,sukv->skv',mass,g.mean(2))
    bias=np.mean((got-y[:,0,None,None])*(got-y[:,1,None,None]),0)
    V=np.mean(np.einsum('u,sukv->skv',mass**2,g.var(2)),0)
    def share(r):
        return 1-np.mean(np.einsum('u,sukv->skv',mass**2,r.var(2)),0)/V
    def proj(X):
        p=X@np.linalg.pinv(X)
        z=np.einsum('ij,sujkv->suikv',p,g,optimize=True)
        return z
    print('method tangent .07 .24 5-node x tied rival,strongest rival')
    for tag,X in [('single',R[:,:10]),('tie',R[:,10:]),('both',R)]:
        print(tag,share(g-proj(X)).round(3))
    h=g.reshape(12,2,36,10,4,2).mean(3)
    np.testing.assert_allclose(g.mean(2),h.mean(2),atol=1e-14)
    B=np.mean(np.einsum('u,sukv->skv',mass**2,h.var(2)),0)
    np.testing.assert_allclose(proj(R).reshape(12,2,36,10,4,2).mean(3).var(2),0,atol=1e-26)
    print('cyclic/srs at 10',(B*10/(V*350/359)).round(3))
    # lower charge in units of multiply adds, excludes all Gaussian work and a second reverse if tied winners differ
    cost=2*(2624*np.array([1,3,3,9])+2464*np.array([1,1,1,9]))
    iid=np.mean(y[:,0]*(1-y[:,1]))
    print('optimistic work per single placement of each type',cost,'Bernoulli var',iid)
    print('full risk RMSE',np.sqrt(bias).round(5))
    for n in (10,20,30,60,90,120,180,360):
        srs=bias+V*(360-n)/(359*n)
        balanced=bias+B*(36-n/10)/(35*n/10)
        ratio=balanced*(n*cost[:,None])/(2880*iid)
        print(n,'iid placements RMSE',np.sqrt(srs[:,1]).round(5),'cyclic RMSE',np.sqrt(balanced[:,1]).round(5),'price vs iid',ratio[:,1].round(2),'best all',round(ratio.min(),2))
    # direct all 36x36 block-pair enumeration verifies balanced risk
    p=h[:,0,:,None]*mass[0]+h[:,1,None,:]*mass[1]
    risk=((p-y[:,0,None,None,None,None])*(p-y[:,1,None,None,None,None])).mean((0,1,2))
    np.testing.assert_allclose(risk,bias+B)
    print('1296 independent shift combinations per base agree')
if __name__=='__main__':main()
