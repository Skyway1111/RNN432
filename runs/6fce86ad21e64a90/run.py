"""Recount the evidence, exercise four development starts or rebuild on the same toolchain."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def compare(file):
    with np.load(file) as a, np.load(HERE/file.name) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    print("Exact replay",file.name)


def call(script, *args):
    subprocess.run([sys.executable, str(HERE/script), *map(str,args)],check=True)


def full(tmp):
    call("check.py")
    for stage in ["design", "prefix"]:
        call("experiment.py",stage,tmp,1024,256)
    call("forecast.py",tmp)
    call("experiment.py","suffix",tmp,1024,256,"--controls",640,64)
    call("pack.py",tmp,tmp/"evidence.npz")
    compare(tmp/"evidence.npz")
    with np.load(HERE/"challenge.npz") as z:
        n = len(z["indices"])
    call("challenge.py",tmp,tmp/"challenge.npz",0,n)
    compare(tmp/"challenge.npz")
    with np.load(HERE/"wide.npz") as wide:
        call("wide.py",tmp,tmp/"wide.npz",len(wide["index"]))
    compare(tmp/"wide.npz")
    with np.load(HERE/"gates.npz") as v:
        call("gates.py",tmp,tmp/"gates.npz",0,len(v["index"]),"--archives",tmp)
    compare(tmp/"gates.npz")
    with np.load(HERE/"followup.npz") as f, np.load(HERE/"evidence.npz") as z:
        y = z["labels"][f["index"],1,:5]
        n = (y[:,1:]!=y[:,:1]).any(1).sum()
    call("follow.py",tmp,tmp/"evidence.npz",tmp/"followup.npz",0,len(y),"--sizes",n,len(y)-n)
    compare(tmp/"followup.npz")


def pilot():
    import torch
    from az import tiny
    from challenge import pairs, report as extra, run
    from experiment import check_baseline, design, prefix, row, stack, suffix
    from forecast import predictions
    from pack import package
    from report import report

    torch.set_num_threads(1)
    seeds = np.array([943075,943040,943097,0])
    weights = np.stack([tiny.initial(int(s)) for s in seeds])
    z = stack([prefix(s,w) for s,w in zip(seeds,weights)])
    z.update(seed=seeds,w=weights,weak=design(weights)[0],radial=design(weights,"radial")[0])
    f = predictions(z["family"][:,:,0])
    s = stack([suffix(row(z,i),i<3) for i in range(4)])
    for i in range(4):
        check_baseline(seeds[i],weights[i],row(z,i),row(s,i))
    data = package(z,s,f)
    report(data, 200)
    ix = pairs(f,z["weak"][:,0]!=z["weak"][:,1],seeds,1)
    extra(run(z,f,ix),data)
    from follow import contrast, extend, report as trace
    contrast(data)
    trace(extend(z,data,ix.ravel()),data)


def archived():
    from report import report
    from challenge import report as extra

    path = HERE/"evidence.npz"
    call("pack.py",HERE,path,"--recount")
    z = dict(np.load(path))
    report(z)
    q = dict(np.load(HERE/"challenge.npz"))
    extra(q,z)
    from wide import report as precision
    precision(dict(np.load(HERE/"wide.npz")),q)
    from gates import report as discrete
    discrete(dict(np.load(HERE/"gates.npz")))
    from follow import contrast, report as trace
    contrast(z)
    trace(dict(np.load(HERE/"followup.npz")),z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full",action="store_true")
    mode.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    if args.pilot:
        pilot()
    else:
        if args.full:
            with tempfile.TemporaryDirectory() as tmp:
                full(Path(tmp))
        archived()
