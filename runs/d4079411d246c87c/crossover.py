"""Exploratory matched-softness and randomized hard labels from identical t0 states."""
import sys
import time
from hashlib import sha256

import numpy as np
import torch as th

from spec import CACHE, PILOT, SPLIT, SWITCH, TEST, TIMES
from train import Trainer, cost, fork_check, labels, setup, weights

# Four trajectories are already in the main experiment: NN,TN,CN,TT.
EXTRA = ((0, 1), (0, 2), (1, 2), (2, 1), (2, 2))
HARD = ((0, 1), (0, 2), (1, 1), (1, 2))
STEPS = np.array([1, 16, 64, 256, 1024, 4096, 8192, 16384])
TARGET = (None, 9, 8)


def origins(trainer, seed, base):
    file = CACHE / f'fork{seed}.pt'
    if file.exists():
        return th.load(file, weights_only=True)
    # Early acquisition blocks may precede the optimizer snapshot.
    states = []
    for a, j in enumerate(TARGET):
        trainer.reset(seed)
        pre, _ = trainer.run(j, TIMES[:SPLIT+1])
        np.testing.assert_array_equal(pre.cpu().numpy(), base[a, 1:SPLIT+1])
        states.append(trainer.save_state())
    th.save(states,file)
    print(seed, 'fork states recovered, all pre-switch checkpoints exact')
    return states


def sampled_graphs(trainer):
    rng = th.Generator(device='cuda').manual_seed(PILOT+1000000)
    for j in (9,8):
        trainer.capture(-j, j, rng)
        x = th.randn(65536,10,device='cuda')
        sampler = rng.get_state()
        y = labels(x, j, rng)
        rng.set_state(sampler)
        u = th.rand(len(x),1,device='cuda',generator=rng).flatten()
        y0 = labels(x, j)
        # The first target in descending order has probability p, except in the middle.
        order = x.argsort(-1)
        y0 = y0.gather(1, order.flip(1))
        winner = (y0.cumsum(1) <= u[:,None]).sum(1).clamp_max(9)
        assert th.equal(y,order.flip(1).gather(1,winner[:,None]).flatten())
        trainer.reset(PILOT)
        rng.manual_seed(PILOT+1000000)
        w, probes = trainer.run(-j, [0,1,8,16])
        trainer.reset(PILOT)
        rng.manual_seed(PILOT+1000000)
        again, x2 = trainer.run(-j, [0,1,8,16])
        assert th.equal(w,again) and th.equal(probes,x2)
        trainer.reset(PILOT)
        _, natural = trainer.run(None, [0,1,8,16])
        assert th.equal(natural,probes)
    print('Hard sampler exact vs sorted CDF for 65536 draws per treatment, graph replay and input pairing exact')
    return rng


def extra(trainer, seed, length, rng):
    base = np.load(CACHE / f'{seed}.npy')
    starts = origins(trainer, seed, base)
    grid = TIMES[(TIMES >= SWITCH) & (TIMES <= SWITCH + length)]
    assert length in (4096,8192,16384)
    for start in starts[1:]:
        assert th.equal(start[1], starts[0][1])
    for a, state in enumerate(starts):
        trainer.restore(state)
        np.testing.assert_array_equal(weights(trainer.net).cpu().numpy(), base[a, SPLIT])
        probe, draw = trainer.run(None, grid[:2])
        np.testing.assert_array_equal(probe[0].cpu().numpy(), base[a, SPLIT+1])
    result = []
    for a,b in (HARD if rng else EXTRA):
        trainer.restore(starts[a])
        j = TARGET[b]
        if rng:
            rng.manual_seed(1000000+seed)
            j = -j
        w,x = trainer.run(j, grid)
        if not result:
            ref = x
        assert th.equal(ref,x) and th.equal(draw,x[:1])
        result.append(w.cpu().numpy())
    saved = np.stack(result)
    assert np.isfinite(saved).all()
    key = 'sample' if rng else 'extra'
    np.save(CACHE / f'{key}{seed}.npy', saved)
    return sha256(saved.tobytes()).hexdigest()


def evaluate(first, count, length, hard):
    from measure import FIELDS, iid, panel, summarize, unpack
    steps = STEPS[(STEPS<=length) & (STEPS>=4096 if hard else True)]
    times = np.searchsorted(TIMES, SWITCH+steps)
    sample, x = panel(TEST, 16384), iid(TEST+1)
    src, dst, shape = ('sample','hard',(2,2)) if hard else ('extra','cross',(3,3))
    for seed in range(first, first+count):
        start = time.monotonic()
        base = np.load(CACHE / f'{seed}.npy')
        raw = np.load(CACHE / f'{src}{seed}.npy')
        scores = np.empty((*shape,len(steps),len(FIELDS)))
        for a,b in np.ndindex(shape):
            if hard:
                ws = raw[HARD.index((a,b+1)), times-SPLIT-1]
            elif (a,b) in EXTRA:
                ws = raw[EXTRA.index((a,b)), times-SPLIT-1]
            else:
                ws = base[a if b == 0 else 3,times]
            for t,row in enumerate(ws):
                scores[a,b,t] = summarize(unpack(row), sample, x)
        assert np.isfinite(scores).all()
        np.save(CACHE / f'{dst}{seed}.npy',scores)
        print(f'CPU {dst} {seed} elapsed={time.monotonic()-start:.3f}s',flush=True)


if __name__ == '__main__':
    first, count, length = map(int,sys.argv[2:])
    mode = sys.argv[1]
    if mode in ('score','score-hard'):
        evaluate(first,count,length,mode=='score-hard')
    else:
        assert mode in ('train','hard')
        setup()
        trainer = Trainer()
        fork_check(trainer)
        rng = sampled_graphs(trainer) if mode=='hard' else None
        for seed in range(first,first+count):
            start = time.monotonic()
            digest = extra(trainer,seed,length,rng)
            print(f'{mode} {seed} +{length} paired sha256={digest} {time.monotonic()-start:.3f}s')
        cost()
