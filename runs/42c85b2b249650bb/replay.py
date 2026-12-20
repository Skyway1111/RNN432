"""Regenerate the deployment forecast and one full held sibling with stock NumPy."""
import sys
import time
import numpy as np
from paths import BASE,ROOT,TMP,load,ordinary,sha,stats
from forecast import forecast


def prospective():
    i = 0
    x = load("query")[:256]
    w = load("test0")[i]
    t = time.process_time()
    result = forecast(w,x,"E")
    print("E forecast cold including shared grid,256 queries",time.process_time()-t,stats())
    np.testing.assert_array_equal(result["virtual"],np.stack([load("test"+k)[i] for k in "AB"]))
    ref = load("whatE")[i]
    assert np.max(abs(result["weights"]-ref[:,0])) < 1.e-12
    assert np.max(abs(result["increment"]-ref[:,1])) < 1.e-12
    p = np.load(TMP/"lawE.npy",mmap_mode="r")[i,:,:len(x)]
    print("prob max abs",np.max(abs(result["prob"]-p)),sha(result["prob"]))
    np.testing.assert_array_equal(result["prob"],p)
    np.savez_compressed(ROOT/"example.npz",initial=w,queries=x,**result)
    print("sealed E standalone forecast agrees",stats())


def target():
    ref = load("test1")[0]
    y = ordinary(0,1)
    print("held stock replay 5630000 5631000",sha(y),sha(ref),"max diff",np.max(abs(y-ref)),stats())
    np.testing.assert_array_equal(ref,y)


if __name__=="__main__":
    prospective() if sys.argv[1]=="forecast" else target()
