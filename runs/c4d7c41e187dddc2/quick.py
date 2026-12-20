"""Score the saved tables from counts and independently replay one model."""
from panel import *
from scipy.special import erfc


def main():
    z=np.load(ROOT/"per_context.npz")
    # axes: base, direction, [scale], context, field; estimates add method before context
    c=z["c"]
    tail=erfc(c[...,5:2:-1]/np.sqrt(2))
    weight=-np.diff(np.concatenate([tail,np.zeros_like(tail[...,:1])],axis=-1),axis=-1)/tail[...,0:1]
    np.testing.assert_allclose(weight.sum(-1),1)
    def mix(x): return (x.mean(axis=-2)*weight[:,:,None,None,:,:]).sum(-1)
    halves=mix(z["ref"].astype(float)/HALF)
    estim=z["est"].astype(float)
    np.testing.assert_allclose(mix(z["fine_main"][:,:,:,None].astype(float))[:,:,:,0],estim[:,:,:,M],atol=7e-8,rtol=0)
    loss=(estim-halves[:,:,:,0:1])*(estim-halves[:,:,:,1:])
    var=halves.mean(3)-halves.prod(3)
    iid=var/np.floor(z["mac"][:,:,:,M]/2880.)
    gate=z["gate"].astype(float)
    print("Saved counts:",z["ref"].shape,"per half per cell",HALF)
    for s,sigma in enumerate(SCALES):
        l=loss[:,:,s].mean((0,1,3))
        a=gate[:,:,s].mean((0,1,3))
        print(sigma,"conditional RMSE, MSE/rank, gate MSE/rank, MSE/dense iid, MSE/live",
              np.sqrt(l[M]),l[M]/l[0],a[M]/a[0],l[M]/iid[:,:,s].mean(),l[M]/l[-1])
    print("maximum conditional TV removed by 9 sigma outer truncation (union bound over 6 lower and arrival)",
          np.max(6*ndtr(-9)/ndtr(c[...,5])+ndtr(-9)/ndtr(-c[...,3])))
    args=next(models())
    f=forecast_model(*args)
    t=reference_model(*args)
    np.testing.assert_equal(f["c"],z["c"][0,0])
    np.testing.assert_equal(t["ref"]*HALF,z["ref"][0,0,0])
    np.testing.assert_equal(f["p"][M].astype(np.float32),z["fine_main"][0,0,0])
    np.testing.assert_equal(f["cost"][:,:,:3].sum(2).astype(np.float32),z["mac"][0,0,0])
    np.testing.assert_equal(np.stack([cond(p,f["c"]) for p in f["p"]]).astype(np.float32),z["est"][0,0,0])
    print("First 96 contexts reproduced, including",2*96*7*3*HALF,"FP64 decisions in two count tables.")


if __name__=="__main__":
    main()
