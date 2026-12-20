import sys
from common import B, K, L, H, Y, ORDERS, start, pool, run, score, suffix, reps
import numpy as np
from az.tiny import unpack
from az.zoo import initialize, training, update, snapshot
from experiments.tiny_sectors import measure
import torch

torch.set_num_threads(1)
seed = 5590000
s, x = start(seed), pool(seed)
head = x[:K*L].reshape(K, L, B, 2)
assert np.all(head[:, :, :B//2, 0] < head[:, :, :B//2, 1])
np.testing.assert_array_equal(head[:, :, :B//2], -head[:, :, B//2:])
norms = np.linalg.norm(head, axis=-1)
np.testing.assert_allclose(norms/norms[0], 1, rtol=1e-14)
ws = np.random.default_rng([seed, 3]).normal(size=(240, 10))
ws[:10,8:] = ws[:10,6:8]
ws[10:20,8] = ws[10:20,6]
ws[20:30,8] = ws[20:30,6] + 1
ws[20:30,9] = ws[20:30,7] + 1
analytic = score(ws)
independent = np.array([measure(unpack(w))[1] for w in ws])
assert np.all(abs(analytic[:,0]-independent)<=analytic[:,1])
print('independent Fraction sectors n', len(ws), 'max error', max(abs(analytic[:,0]-independent)))
p = ORDERS[[351]]
out, pre, end, path, work, cpu = run(s, x, p, trace=True)
assert work == H and np.isfinite(path).all()
matched, terminal = suffix(pre, x[K*L:])
np.testing.assert_array_equal(end, terminal)
ordered = np.concatenate([head[p[0]].reshape(-1, B, 2), x[K*L:]])
net = training(initialize(seed, (2,2)).double())
errors = []
for t, batch in enumerate(ordered[:128 if len(sys.argv)==1 else H], 1):
    batch = torch.from_numpy(batch)
    update(net, batch, batch.argmin(1))
    errors.append(np.abs(snapshot(net)[0]-path[t,:10]).max())
print('stock torch FP64 max parameter error',max(errors), 'updates',len(errors),
      'full trace min slack',out[0,1,5], 'CPU s',cpu)
assert max(errors) < 1e-10
for mode in (0,1,2,3,4,5):
    test = ORDERS[[5, 8, 99, 305, 366, 601]]
    data = reps() if mode else x
    a, b, c, _, work, _ = run(s, data, test, mode)
    for idx, order in enumerate(test):
        u, v, w, *_ = run(s, data, order[None], mode)
        for full, single in ((a,u), (b,v), (c,w)):
            np.testing.assert_array_equal(full[idx], single[0])
    print('shared vs direct paths',mode,len(test),'work',work)
