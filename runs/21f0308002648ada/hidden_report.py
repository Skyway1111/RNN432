"""Independent within-bin reference risk and cross-panel forecasts."""
import numpy as np

from common import ROOT
from masked import RULES
from report import bands, fields, panel, ratio


def report(kind):
    data,counts = [],[]
    for i in range(0,192,48):
        with np.load(ROOT/f"masked{kind}{i}.npz") as z:
            np.testing.assert_array_equal(z["starts"],np.arange(i,i+48))
            np.testing.assert_array_equal(z["rules"],RULES)
            data.append(z["totals"]*1000/z["n"])
            counts.append(z["counts"])
            n = int(z["n"])
    total = np.concatenate(counts).sum(0)
    print("\nAll K magnitudes masked, only ranks known",kind,n,"per learner")
    print("active, K=1, mean prefix control points, mean prefix budget",total[0],total[3],total[1:3]/total[0])
    v = np.concatenate(data)
    im, ih, ix, iz = [RULES.index(s) for s in ("maxSec","maxHit","sumSec","maxMin")]
    pred,err,risk = [v[...,j] for j in range(3)]
    tests = {"pooled .75 hit - max":.75*risk[:,:,0,ih,0]-risk[:,:,0,im,0],
             "K>1 .90 hit - max":.90*risk[:,:,2,ih,0]-risk[:,:,2,im,0],
             "K>1 max - sum":risk[:,:,2,im,0]-risk[:,:,2,ix,0]}
    bands(tests,5438012,"exploratory masked tests ×1000")
    print("Bias is estimate of hit mass - true hit mass. All conditional risks and biases x1000 per history.")
    print("Positive V5 bias overstates the incidence advantage of the veto.")
    for r,name in enumerate(("pooled","K=1","K>1")):
        print(name,"columns: signed hit bias, V5 bias, hit MSE and isolated-fifth MSE x1000")
        for j,rule in enumerate(RULES):
            b = err[:,:,r,j].mean(0)*np.array([-1,1])
            print(f"{rule:11}",np.column_stack([b,risk[:,:,r,j].mean(0)]).ravel())
        if r != 1:
            for control in ("maxHit","maxMin","sumSec","anti","shareMax","shareLatin"):
                print(name,"maxSec /",control,"MSE interval",ratio(risk[:,:,r,im,0],risk[:,:,r,RULES.index(control),0]).round(4).tolist())
    print("Aggregate absolute hit bias sum-max",abs(err[:,:,0,ix,0].mean(0))-abs(err[:,:,0,im,0].mean(0)))
    raw,_ = panel(kind)
    h = fields(1000*raw[:,:,:2,0]/raw[:,:,:2,0,:1])
    ref = np.stack([h["delta"],h["v5"]],-1)
    # The forecast (independent inputs, same learner) is scored against two independent reference halves.
    print("Per-start MSE / zero, cross-half truth-noise corrected; target Delta then V5; 3rd center call charged separately")
    base = ref[:,0]*ref[:,1]
    print("Denominators x10^-6",base.mean(0))
    for r in ("maxHit","maxSec","maxMin","sumSec","randomSec","shareMax","shareLatin","constant"):
        if r == "constant":
            # Prospective calibration from #2261/#2269, common to all starts.
            pred1 = np.array([[.448,.448*.825],[.668,.668*.934]])[None]
        else:
            pred1 = pred[:,:,0,RULES.index(r)]
        residual = (pred1-ref[:,0])*(pred1-ref[:,1])
        print(r,ratio(residual,base).round(4).tolist())


if __name__=="__main__":
    report("open")
    report("transfer")
