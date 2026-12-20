"""A switch pair with an exactly known conditional success law."""
from itertools import product
from scipy.integrate import quad
from project import *

A,B=2.25,.15
C=np.array([[6.,7.,9.,A,B,0.]])

def circuit(eta,rho,level,clip):
    a,R,O=np.zeros(16),np.zeros((16,16)),np.zeros((10,16))
    a[[0,1,5,6]]=[1,-1,1,-1]
    R[2,0]=R[3,1]=R[4,2]=1.
    R[5,2],R[6,2]=-eta/B,eta/B
    O[:9,5:7]=1.
    O[9,4]=level/B
    if clip: R[5:7,1]=-rho
    else: O[:9,3]=-rho
    return np.r_[a,R.ravel(),O.ravel()]

def exact(eta,rho,level):
    def f(x):
        p=min(1.,2*ndtr((level-abs(x-eta))/rho))
        return np.exp(-.5*x*x)*p
    pts=[a for a in [eta-level,eta+level] if B<a<A]
    v,e=quad(f,B,A,points=pts,epsabs=1e-13,epsrel=1e-13)
    assert e<1e-10
    return v/(np.sqrt(2*np.pi)*(ndtr(A)-ndtr(B)))

def check():
    g=rng(5458100)
    x=-abs(g.normal(size=(2048,10)))
    x[:,0]=0.
    x[:,6:8]=[A,B]
    x[:,9]=ndtri(g.uniform(ndtr(B),ndtr(A),len(x)))
    results=[]
    for quantile,rho,level in product((.35,.5,.65),(.08,.2,.5,1.,2.),(.01,.05,.1,.2,.4)):
        eta=ndtri(ndtr(B)+(ndtr(A)-ndtr(B))*quantile)
        target=exact(eta,rho,level)
        scores=[]
        for clip in (True,False):
            w=circuit(eta,rho,level,clip)
            h=np.zeros((len(x),16))
            for value in x.T: h=np.maximum(0,h@w[16:272].reshape(16,16).T+value[:,None]*w[:16])
            z=h@w[272:].reshape(10,16).T
            expected=abs(x[:,9]-eta)+rho*x[:,8]
            np.testing.assert_allclose(z[:,0],np.maximum(expected,0.) if clip else expected,atol=1e-14)
            np.testing.assert_equal(z.argmax(1)==9,expected<level)
            scores.append([estimate(w,C,*a)[0][0,0,1] for a in [(4,1,'near'),PRIMARY,(10,1,'near')]])
        results.append([quantile,rho,level,target,*scores[0],*scores[1]])
    a=np.array(results)
    err=a[:,4:].reshape(-1,2,3)-a[:,3,None,None]
    diff=abs(err[:,0]-err[:,1])
    print('Toy gate pair: 75 exact cells x 2 decision-equivalent circuits, 2048 physical decisions each agreed. near4 pair near10.')
    for clip,tag in enumerate(['two clipped gates','outer clip removed']):
        print(tag,'MAE',abs(err[:,clip]).mean(0),'RMSE',(err[:,clip].var(0)+err[:,clip].mean(0)**2)**.5)
    print('pooled MAE',abs(err).mean((0,1)),'max change at identical decisions',diff.max(0))
    print('selected largest discrepancy for pair. quantile rho c actual, 3 clipped, 3 unclipped',a[diff[:,1].argmax()])
    np.save(TMP/'example.npy',a)
if __name__=='__main__': check()
