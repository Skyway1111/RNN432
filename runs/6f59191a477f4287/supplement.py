"""Exploratory point controls and paid-price sensitivity, paired resampling."""
import numpy as np
from score import METHODS, read
from stats import CAP, HERE, band, loss, resample, show, truth


def report():
    main, iid, _ = read()
    with np.load(HERE/"control.npz") as f:
        extra = f["data"]
        np.testing.assert_array_equal(f["starts"],2160000+np.arange(32,192))
    assert extra.shape == (160,4,4,2,3,7)
    assert np.all(extra[...,1]<=CAP[None,None,:,None,None])
    assert np.all(extra[...,1]>=extra[...,6])
    assert np.isfinite(extra).all()
    data = np.concatenate([main,extra],axis=-2)
    cols = list(METHODS)+["C","C0","Cell"]
    p = truth(3,np.arange(32,192))
    y = data[...,0]
    err, _, iid0, bias = loss(y,p)
    full = np.broadcast_to(iid0,y.shape)
    budget = CAP[None,None,:,None,None]
    actual = full*(budget//2880)/(data[...,1]//2880)
    print("C=other-point secants, C0=identical queries with control disabled, Cell=spend on more points")
    print("C C0 Cell stops, mean paid fraction, maximum absolute signed bias")
    print((extra[...,2]<extra[...,3]).sum((0,1,2,3)),(extra[...,1]/budget).mean((0,1,2,3)),
          np.abs(bias[..., -3:].mean((0,1))).max((0,1)))

    def contrast(a, pairs):
        def field(name):
            if name is None:
                return 0.
            return a[...,cols.index(name)]
        return np.stack([field(left)-field(right) for left,right in pairs],-1)

    for paid in (False, True):
        stats = np.stack([err.mean(1),(actual if paid else full).mean(1)],axis=-1)
        avg, draws = resample(stats,5198004)
        a = avg[...,0]/avg[...,1]
        b = draws[...,0]/draws[...,1]
        print("Actual spend" if paid else "Full cap", "MSE / iid and paired difference, 20k starts")
        comparisons = [("C",None), ("Cell",None), ("C","C0"),("C","Cell"),("C","P"),("C","G"),
                       ("P","G"),("Fsafe","G"),("G","A"),("H","G")]
        x = contrast(a,comparisons)
        u = contrast(b,comparisons)
        labels = [l if r is None else l+"-"+r for l,r in comparisons]
        print("Pooled across the eight cells. Simultaneous 95% bands within this family")
        show(band(x.mean((0,1)),u.mean((1,2))),labels)
        if not paid:
            print("Cell estimates, simultaneous 95% within family")
            show(band(x,u),labels)
        else:
            sens = [("P","J"),("G","J"),("H","J"),("J","A0"),("P","E8"),("H","P")]
            print("Other pooled actual-spend sensitivities against reallocated work, joint 95%")
            show(band(contrast(a,sens).mean((0,1)),contrast(b,sens).mean((1,2))),
                 [l+"-"+r for l,r in sens])
            print("G-A, P-G by cell at actual spend, simultaneous 95%")
            show(band(x[...,[8,6]],u[...,[8,6]]),["G-A","P-G"])
    empirical = (err[..., -3]-err[..., -2]).mean((0,1))/iid0[...,0].mean((0,1))
    print("C-C0 as fraction of iid",empirical.round(6))
    print("Max change in mean over 160 starts and four layouts C-C0",
          np.abs((y[..., -3]-y[..., -2]).mean((0,1))).max())


if __name__ == "__main__":
    report()
