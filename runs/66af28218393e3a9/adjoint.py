"""Explicit CPU BPTT, verified bitwise against full autograd on the same batches."""
import torch as th
import torch.nn.functional as F


def gradients(group,x,q,fresh):
    b,n = x.shape
    d = next(iter(group.nets.values()))[0].hidden_size
    w = group.w.detach()
    xx = x.T.contiguous().view(-1,1)
    rep = fresh.T.contiguous().view(-1,1)
    gb = th.empty(n,b,d)
    edits = []

    def backward(delta):
        go = delta.T@h[-1]
        gr = th.zeros_like(r)
        v = delta@o
        for t in reversed(range(n)):
            u = th.ops.aten.threshold_backward(v,h[t],0.)
            gb[t] = u
            if t:
                gr += u.T@h[t-1]
                v = u@r
        gi = gb.view(-1,d).T@inp
        return th.cat([gi.flatten(),gr.flatten(),go.flatten()])

    for j,arm in enumerate(group.nets):
        i = w[j,:d]
        r = w[j,d:d+d*d].view(d,d)
        o = w[j,d+d*d:].view(n,d)
        inp = rep if arm=='R' else xx
        val = (inp*i).view(n,b,d).unbind()
        h = [val[0].relu()]
        for v in val[1:]:
            h.append((h[-1]@r.T).add_(v).relu_())
        if arm in 'BC':
            delta = -q[arm]/b
        else:
            if arm in 'uv':
                delta = -q['f' if arm=='u' else 'l'].clone()
                delta.scatter_add_(1,q['N'][:,None],th.ones(b,1))
                edits.append(backward(delta/b))
                arm = 'N'
            out = (h[-1]@o.T).requires_grad_()
            delta = th.autograd.grad(F.cross_entropy(out,q[arm]),out)[0]
        group.w.grad[j] = backward(delta)
    return edits
