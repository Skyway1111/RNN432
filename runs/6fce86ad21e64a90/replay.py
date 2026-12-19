"""Replay numerical controls and verify exact equality to the stored suffix data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiment import build, check_baseline, prefix, read_blocks, row, suffix
from pack import load


def replay(root, responders=False):
    torch.set_num_threads(1)
    build()
    z = load(root)
    s = read_blocks(root, "suffix", len(z["seed"]))
    with np.load(root/"frozen.npz") as f:
        g = z["weak"][:,0] != z["weak"][:,1]
        pick = np.unique(np.r_[np.flatnonzero(g)[:4],np.flatnonzero(g & f["risk"][:,1])[:4],
                                np.flatnonzero(~g)[:4]])
    if responders:
        from forecast import sides
        y = sides(s["final"][:,1,:5])
        pick = np.flatnonzero(g & s["controlled"] & (y[:,:1]!=y[:,1:]).any(1))[:4]
    def repeat(i):
        y = row(z,i)
        x = row(s,i)
        p = prefix(y["seed"], y["w"])
        for k, v in p.items():
            np.testing.assert_array_equal(y[k], v, err_msg=k)
        a = suffix(p,bool(x["controlled"]))
        for k, v in a.items():
            np.testing.assert_array_equal(x[k], v, err_msg=k)
        check_baseline(y["seed"],y["w"],p,a)
        return int(y["seed"])
    with ThreadPoolExecutor(2) as pool:
        print("Bitwise full replay, all fields, plus stock U,D at cut, prefix and endpoint",
              list(pool.map(repeat,pick)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--responders",action="store_true")
    args = parser.parse_args()
    replay(args.root, args.responders)
