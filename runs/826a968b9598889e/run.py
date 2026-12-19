"""Run stages on consecutive starts. No ledger access."""
import sys

import numpy as np

from base import read, write


def stage(name, i):
    if name == "mask":
        from start import prefix, select
        fork = prefix(i)
        write("fork",i,**fork)
        return select(i,fork["root"])
    if name == "cut":
        from start import clamp
        return clamp(i,read("fork",i),read("mask",i)["O"])
    if name == "pred":
        from predict import predict
        fit = np.array([.7,1.]) if i<0 else read("calib",0)["scale"]
        return predict(i,read("cut",i),fit)
    if name in ("trial","repeat"):
        from trial import trial
        return trial(i,2 if name=="trial" else 3)
    if name in ("score","repScore"):
        from score import score
        return score(i,name=="repScore")
    if name == "account":
        from account import measure
        return measure(i)
    if name == "sites":
        from specific import design
        return design(i)
    if name in ("sparse", "repSparse"):
        from specific import test
        return test(i, 2 if name=="sparse" else 3)
    if name=="tangent":
        import tangent
        return tangent.forecast(i,read("cut",i),read("pred",i))
    if name=="anchor":
        import tangent
        return tangent.anchor(i)
    if name=="count":
        from recount import tally
        return tally(i)
    if name=="decisions":
        from decisions import test
        return test(i)
    if name in ("lesson","pulse"):
        import pulse
        return pulse.forecast(i) if name=="lesson" else pulse.trial(i)
    if name=="precision":
        from precision import run
        return run(i)
    raise ValueError(name)


if __name__=="__main__":
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        for name in sys.argv[3:]:
            write(name,i,**stage(name,i))
