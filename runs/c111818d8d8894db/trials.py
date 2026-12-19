"""Stock AdamW suffixes with paired pulse and adjacent batch order interventions."""
import numpy as np
import torch

from az import zoo
from design import make, permute, SIGNS
from pulse import T, backward, data, restore

EXTEND = ('FP','FQ','FA','FN','Fcut','Fsham')


def trajectory(rows, age, root, rate, signs, add, extra):
    state = restore(root, age, rate)
    net, opt, clock = state
    out = []
    order = np.arange(T) if signs is None else permute(signs)
    if add is not None:
        injection = torch.as_tensor(add, dtype=torch.float32).split((16,256,160),1)
    for j, ix in enumerate(order):
        if add is None:
            zoo.update(state, *rows[ix])
        else:
            backward(net, *rows[ix])
            for p, force in zip(net.parameters(), injection):
                p.grad.add_(force[j].view_as(p))
            opt.step()
            clock.step()
        out.append(zoo.flat(net))
    end = zoo.snapshot(state)
    if extra:
        for j in range(T,T+64):
            zoo.update(state,*rows[j])
            if j+1 in (T+2,T+8,T+32,T+64):
                out.append(zoo.flat(net))
    return np.stack(out),end[1:]


def train(i, age, bank, repeat=False, subset=None):
    rows = data(i, 3 if repeat else 2, T+64)
    out = {}
    done = {}
    for name,(rate,signs,add) in make(bank,age,repeat).items():
        if subset is not None and name not in subset:
            continue
        extra = name in EXTEND and not repeat
        # Duplicates in the sweep must agree even when the chosen k is extreme.
        key = (rate, None if signs is None else signs.tobytes(), None if add is None else add.tobytes())
        if key in done and not extra:
            alias = done[key]
            out[name] = out[alias][:,:T]
            out[name+'mv'] = out[alias+'mv']
            continue
        w, mv = zip(*(trajectory(rows,age,bank['root'],rate,
                                 None if signs is None else side*signs,
                                 None if add is None else side*add/bank['s'],extra) for side in SIGNS))
        out[name] = np.stack(w)
        out[name+'mv'] = np.stack(mv)
        done[key] = name
    return out


def delta(w, s):
    return (w[0]-w[1])/(2*s)
