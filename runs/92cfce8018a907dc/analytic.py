"""Two deterministic failure modes on explicit width-16, length-10 weights."""
from adjoint import *
from scipy.integrate import quad


def counterexample():
    w=np.zeros(432)
    u,R,O=unpack(w)
    u[0]=u[10]=1
    R[np.arange(1,10),np.arange(9)]=1
    R[10,8]=.125
    O[1,9]=.25
    O[1,0]=8.
    O[2,9]=.3125
    O[2,10]=1.
    c=contexts(np.r_[3.,2.,1.,np.zeros(7)][None,:])
    p=c.p[0]
    a,b,r,_=anchor(w,c)
    assert r[0]==2 and b[0,-1]<0 and np.count_nonzero(b)==1
    threshold=.5625/7  # exact physical threshold
    zh=-a[0]/b[0,-1]
    zy=Q(F(threshold)/p)
    assert zh<zy
    print('opposite analytic a beta_last z_pred_upper z_true_lower',a[0],b[0,-1],zh,zy)
    for k in (0,.5):
        # Hard threshold and softened negative-correlation control.
        m=F(zh/np.hypot(1.,k))
        ph=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
        I=quad(lambda t: F((zh-t)/k)*ph(t),zy,np.inf)[0] if k else 0.
        cv=I-m*F(-zy)
        assert cv<0
        x=np.zeros((1,32768,7))
        x[0,:,-1]=Q((np.arange(32768)+.5)/32768)
        pred,lab=panel(w,c.inputs(x))
        y=(pred==lab).astype(float)
        mu,d=linear(a,b,x,k)
        np.testing.assert_allclose(mu,m,atol=1e-15)
        assert ((x[:,:,-1]>zy)==y).all()
        np.testing.assert_allclose((y*d).mean(),cv,atol=4e-5)
        print('k mean truth covariance direct',k,m,F(-zy),cv,(y*d).mean())
    O[1,0]=0.
    a2,b2,_,_=anchor(w,c)
    assert np.array_equal(a2,a) and np.array_equal(b2,b)
    assert not np.any(np.equal(*panel(w,c.inputs(x))))
    print('remove readout 8: identical local margin and derivative, zero success')
    # A deactivated outsider can be completely invisible at the anchor.
    O.fill(0)
    O[1,9],O[2,9],O[3,0]=.25,.125,1.
    a3,b3,_,_=anchor(w,c)
    assert a3==.375 and not np.any(b3)
    empirical=np.equal(*panel(w,c.inputs(x))).mean()
    np.testing.assert_allclose(empirical,F(.75)/p,atol=4e-5)
    print('inactive outsider: beta=0 p predicted 1, true',F(.75)/p,empirical)
if __name__=='__main__':
    counterexample()
