"""Independent differentiable implementation, forward and algebra checks."""
import sys
from itertools import product
import numpy as np
import torch
from cases import Data, Net, Prefix, rng, weights
from bounds import independent_sums, spans
from learn import WEIGHTS, bptt, loss_grad

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_available()


def audit():
    g = rng(5508950, 0)
    for d in (4, 8, 16):
        cases = [2**np.arange(d, dtype=object), np.arange(d, dtype=object)+1,
                 g.integers(-2000, 2000, d).astype(object)]
        for c in cases:
            clear = len({sum(u*v for u, v in zip(bits, c)) for bits in product((0, 1), repeat=d)}) == 2**d
            assert independent_sums(c) == clear
    _, w = weights('dev')
    for trial, net in enumerate([Net.read(w[1, 0]), Net.read(g.normal(0., .5, 32))]):
        q, i, j = 16, 49, 8
        data = Data(5508951+trial, (q, i, j), len(net.O))
        p = Prefix(net, data.p)
        x, y = data.full(), data.truth()
        yq = y[:4*q].reshape(-1, 4)
        np.testing.assert_array_equal(yq[:, ::-1], yq)
        assert np.all(yq[:, 0] != yq[:, 1])
        np.testing.assert_array_equal(y[-j:], len(net.O)-1)
        np.testing.assert_array_equal(np.sum(x > x[:, -1:], 1)[4*q:4*q+i]+1, data.sample_rank())
        history = net.feed(x, True)
        z = history[-1]@net.O.T
        np.testing.assert_allclose(history[-1], np.maximum(0., data.inputs(p, net)), atol=1.e-12)
        tau = .63
        val, grad = loss_grad(z, y, q, i, j, tau, value=True)
        rec = torch.tensor(net.R, requires_grad=True)
        a, out = torch.tensor(net.a), torch.tensor(net.O)
        h = torch.zeros(len(x), len(net.a), dtype=torch.double)
        for token in torch.tensor(x).T:
            h = torch.relu(h@rec.T+token[:, None]*a)
        logits = h@out.T
        logits.retain_grad()
        label = torch.tensor(y)
        pick = torch.arange(len(x))
        terms = (logits-logits[pick, label][:, None])/tau
        m = torch.nn.functional.one_hot(label, len(net.O)).bool()
        cells = terms[~m].reshape(len(y), -1)
        loss = 0.
        for coeff, part in zip(WEIGHTS, (cells[:4*q].reshape(q, -1), cells[4*q:-j], cells[-j:])):
            loss += coeff*torch.logsumexp(torch.nn.functional.pad(part, (1, 0)), 1).mean()
        loss.backward()
        np.testing.assert_allclose(val, loss.item(), atol=1.e-12)
        np.testing.assert_allclose(grad, logits.grad.numpy(), rtol=1.e-10, atol=1.e-13)
        np.testing.assert_allclose(rec.grad.numpy().T, bptt(grad@net.O, history, net.R),
                                   rtol=1.e-9, atol=1.e-12)
        print('forward, labels, loss, all logits and tied gradients OK', len(a), len(out),
              'full span', spans(net, data, p))
    print('ternary tests matched brute force. PyTorch', torch.__version__)


if __name__ == '__main__':
    audit()
