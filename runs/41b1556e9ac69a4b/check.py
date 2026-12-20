from panel import *
from scipy.special import erfc
HOME = Path(__file__).resolve().parent
TMP = HOME / ".cache"
LIB.reuse.argtypes = [P,I,P,P,I,P,P]
LIB.reuse.restype = None

def reuse(w,c):
    p=np.full((len(c),7,3),np.nan)
    work=np.zeros((len(c),4))
    z=cuts(c,4)
    LIB.reuse(ptr(w),len(c),ptr(c),ptr(z),0,ptr(p),ptr(work))
    assert np.isfinite(p).all() and (work[:,0]>0).all()
    return p,work

def rescore():
    with np.load(ROOT/"per_context.npz") as z:
        c=z["c"]
        u=erfc(c[...,5:2:-1]/np.sqrt(2))
        a=-np.diff(np.concatenate([u,np.zeros_like(u[...,:1])],-1))/u[...,0:1]
        p=z["fine_main"].astype(float)
        y=z["ref"].astype(float)/256
        def mix(x): return (x.mean(-2)*a[:,:,None,None]).sum(-1)
        r=mix(y)
        f=mix(p[:,:,:,None])[:,:,:,0]
        np.testing.assert_allclose(f,z['est'][:,:,:,M],atol=7e-8,rtol=0)
        loss=(z['est']-r[:,:,:,0:1])*(z['est']-r[:,:,:,1:])
        for s,ratio in enumerate([.185,.128]):
            l=loss[:,:,s].mean((0,1,3))
            print('rescore #2323 from archived counts',SCALES[s], 's4 RMSE, MSE/rank, MSE/live uncapped',np.sqrt(l[M]),l[M]/l[0],l[M]/l[-1])
            assert abs(l[M]/l[0]-ratio)<.001
            err=(f[:,:,s]-r[:,:,s].mean(2))
            print('by X 2..9 signed bias*1e3, conditional MSE*1e6')
            for k in range(2,10):
                sel=c[:,:, :,2]==k
                print(k,sel.sum(),err[sel].mean()*1000,loss[:,:,s,M][sel].mean()*1e6)
        print('archived #2323 bias^2',np.load(ROOT/'bias.npz')['stats'][:,:,:,1].mean((0,1)))
        g=rng(5450000)
        for b in range(6):
            w=read_model(b)+.002*g.normal(size=432)
            cc=c[b,0,:16]
            p,cost=reuse(w,cc)
            p2=solve(w,cc,"s4")[0]
            np.testing.assert_array_equal(p,p2)
        print("published dense/sparse code agrees bitwise on",6*16*21,"old cells with new allowed noise")
if __name__ == '__main__': rescore()
