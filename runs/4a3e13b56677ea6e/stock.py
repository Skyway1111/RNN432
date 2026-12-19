"""Exploratory check with ARC's eager optimizer and scheduler, no CUDA graph."""
import numpy as np
import torch as th

from train import HERE, RATES, cost, model, setup, update, weights


def eager(seed, warmup):
    net = model(seed).cuda()
    opt = th.optim.AdamW(net.parameters(), lr=.01, weight_decay=.001)
    scheduler = th.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(t / warmup, 1) * max(.01 ** (2*t / 2**20), .01))
    batches = []
    rates = RATES[int(warmup == 4096)]
    ws = []
    for t in range(4096):
        assert abs(opt.param_groups[0]['lr'] - rates[t]) < 1e-15
        x, _ = update(net, opt)
        scheduler.step()
        if (t+1) % 512 == 0:
            batches.append(x)
        if (t+1) in (2048, 4096):
            ws.append(weights(net))
    return th.stack(ws), th.stack(batches)


if __name__ == '__main__':
    setup()
    pairs = []
    for seed in range(43200, 43208):
        a, x = eager(seed, 16384)
        b, y = eager(seed, 4096)
        assert th.equal(x, y)
        pairs.append(th.stack([a, b]))
        print(f'{seed} native eager 2x4096 steps complete')
    from measure import cases, measure, CHUNK
    data = cases('cuda', 302156)
    ws = th.stack(pairs).double().reshape(-1, 432)
    scores = []
    for block in ws.chunk(2):
        counts = sum(measure(block, *(v[k:k+CHUNK] for v in data)) for k in range(0, 4*CHUNK, CHUNK))
        scores.append(counts / (4*CHUNK))
    scores = th.cat(scores).cpu().numpy().reshape(8, 2, 2, -1)
    assert np.isfinite(scores).all()
    np.save(HERE / 'stock.npy', scores)
    cost()
