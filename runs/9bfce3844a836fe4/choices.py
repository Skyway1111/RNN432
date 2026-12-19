"""Post-outcome check of ties versus opposite strict choices, and direct iid decisions."""
from archive import *
from report import estimate


def angular(a,b):
    cuts=np.union1d(a[0],b[0])
    mass=np.diff(np.r_[0,cuts])
    mid=cuts-mass/2
    i=np.searchsorted(a[0],mid)
    j=np.searchsorted(b[0],mid)
    assert mass[a[2][i]!=b[2][j]].sum()<1e-12
    return matrix(a[1][i],b[1][j],a[2][i],mass)


def matrix(a,b,label,mass=None):
    ids=9*label+3*(a+1)+b+1
    w=np.bincount(ids,weights=mass,minlength=18).reshape(2,3,3)
    return w if mass is not None else w/len(label)


def direct(w,x,y):
    a,R,O=tiny.unpack(w)
    h=np.maximum(0,x[:,None]*a)
    f=np.maximum(0,h@R.T+y[:,None]*a)
    logits=f@O.T
    return np.sign(logits[:,1]-logits[:,0]).astype(int)


def explain(a,b,q,tag):
    print(tag,a,'rows',b,'columns; strict 0, tie, strict 1')
    exact=q.mean(0)
    print('mass matrix',exact.sum(0))
    # Flags for hard decisions (first index wins ties).
    t,i,j=np.indices((2,3,3))
    improve=((i==2)==t).astype(int)-((j==2)==t).astype(int)
    for case,m in [('strict opposite',abs(i-j)==2),
                   ('first strict, second tied',(i!=1)&(j==1)),
                   ('first tied, second strict',(i==1)&(j!=1))]:
        row=(q*m*improve).sum((1,2,3))
        print(case,'mass',exact[m].sum(),'changed argmax',exact[m&(improve!=0)].sum())
        estimate('  contribution to accuracy gap',row)


def check():
    pairs=[('N','S'),('IC','IA'),('Hi','Lo'),('T','IAC')]
    q=load('main')
    print('Exploratory exact angular breakdown. Direct Gaussian check n=8192 per seed, stage 8')
    for tag,w in [(END,q['warm'][:,:,0]),(LAST,q['late'][:,-1])]:
        totals=[]
        sampled=[]
        for seed,weights in zip(q['seed'],w):
            z={key:geometry(weights[NAMES.index(key)])[0] for a in pairs for key in a}
            totals.append([angular(z[a],z[b]) for a,b in pairs])
            x,y=rng(seed,8).standard_normal((2,8192))
            sampled.append(matrix(direct(weights[0],x,y),direct(weights[NAMES.index('S')],x,y),(y<x).astype(int)))
        totals=np.stack(totals)
        err=(np.stack(sampled)-totals[:,0]).mean(0)
        print(tag,'direct N,S joint signed mass by label max absolute discrepancy',abs(err).max())
        assert abs(err).max()<.002
        for i,(a,b) in enumerate(pairs):
            explain(a,b,totals[:,i],tag)


if __name__=='__main__':
    check()
