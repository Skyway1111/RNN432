"""Verify deterministic fields after a full training replay."""
from study import load,HERE,cost
import numpy as np

if __name__=="__main__":
    a=load(HERE/"data.npz")
    b=load(HERE/".tmp"/"rebuilt.npz")
    assert a.keys()==b.keys()
    for k in a.keys()-{"meter","setup","pretime","draw","tailtime","evaltime","wall"}:
        np.testing.assert_array_equal(a[k],b[k])
        print(k,"exact",a[k].shape)
    cost()
