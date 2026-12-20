"""Short independent checks of fitted weights, all major counterfactuals and secants."""
import numpy as np

from common import ROOT, archive, copies
from probe import batch, learners
import radius


def verify():
    from train import run, STEPS
    train = run(5430000,[5430200,0],STEPS)
    with np.load(ROOT / "fresh0.npz") as z:
        np.testing.assert_array_equal(z["state"][0],train)
    print("Fresh 5430000 CPU training, exact W, m, v match")
    for index,kind,key,noise in ((0,"open",5431100,5431000),(191,"transfer",5431300,5431200)):
        w = copies(learners(kind)[index],index,noise)
        data = []
        for b in range(8):
            item, names = batch(w,[key,index,b],audit=b==0)
            data.append(item)
        counts = np.array(data).reshape(2,4,*data[0].shape).sum(1)
        with np.load(ROOT/f"{kind}{48*(index//48)}.npz") as z:
            np.testing.assert_array_equal(np.array(names),z["names"])
            np.testing.assert_array_equal(counts,z["counts"][index%48])
        print(kind,index,"8-block P1–P5 replay, NumPy controls first 16384, all scales passed")
    radius.audit_synthetic()
    w = copies(archive()[0],0)[:2]
    data = [radius.row(w,[5432000,0,b],audit=b==0) for b in range(4)]
    with np.load(ROOT/"radius5432000_0.npz") as z:
        for tag,samples in zip(("risk","flips"),zip(*data)):
            np.testing.assert_array_equal(np.sum(samples,0),z[tag][0])
    print("P6 65536 histories on 2322000, two noise levels, first 512 root partitions matched")


if __name__=="__main__":
    verify()
