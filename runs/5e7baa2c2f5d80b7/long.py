"""Preselected continuations. Alternate unselected and prospectively flagged starts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np

from az import tiny
from experiment import PAIR, advance, batch, digest, kernel, suffix
from transfer import candidates


def choose(z):
    possible = candidates(z)
    return np.column_stack([np.arange(64), possible[possible >= 64][:64]]).ravel()


def path(lib, seed, state, powers):
    work = state.copy()
    start = 2**(powers[0]-1)
    rng = suffix(seed, start, False)
    out = []
    for k in powers:
        for t in range(start, 2**k, 512):
            advance(lib, t, batch(rng, 512), work)
        out.append(work[:, 0].copy())
        start = 2**k
    return np.stack(out), work


def replay(z, i):
    """Check original L,H weights and moments from T with stock az.tiny."""
    from experiment import edit
    row = z["meta"][i]
    seed, t = row[:2]
    work = edit(row, z["state"][i])[PAIR]
    rng = suffix(seed, t, False)
    for step in range(t, tiny.WARMUP, 512):
        length = min(512, tiny.WARMUP-step)
        tiny._kernel()(int(step), length, 2, batch(rng, length), work, np.empty((length, 2, 10)))
    np.testing.assert_array_equal(work[:, 0], z["final"][i, PAIR])
    np.testing.assert_array_equal(work[:, 1:], z["post"][i])


def extend(source, output, n, resume=None, pilot=False):
    z = dict(np.load(source))
    lib = kernel()
    if resume:
        short = np.load(resume)
        ix = short["indices"][:n]
        work = short["terminal"][:n]
        powers = range(17, 21)
    else:
        ix = np.arange(n) if pilot else choose(z)[:n]
        work = np.concatenate([z["final"][ix][:, PAIR, None], z["post"][ix]], axis=2)
        for i in ix[:4]:
            replay(z, i)
        print("First", len(ix[:4]), "L,H warm weights AND moments bitwise vs stock")
        powers = range(15, 17)
    seeds = z["meta"][ix, 0]
    tasks = zip(seeds, work)
    tic = time.process_time()
    with ThreadPoolExecutor(2) as pool:
        checkpoints, terminal = map(np.stack, zip(*pool.map(lambda row: path(lib, *row, powers), tasks)))
    print("continuation", powers, "N", len(ix), "SHA256", digest(ix, checkpoints, terminal),
          f"CPU {time.process_time()-tic:.3f} s")
    np.savez(output, indices=ix, checkpoints=checkpoints, terminal=terminal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("n", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--pilot", action="store_true")
    extend(**vars(parser.parse_args()))
