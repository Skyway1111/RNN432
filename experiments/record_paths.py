"""How does the earlier record change the response to the next one?

Finding: research/findings/records.md
"""
from itertools import combinations

import numpy as np

from az.model import NAMES, load
from az.zoo import SEEDS, SEQS, checkpoint
from experiments.reversal import advance
from experiments.reversal_gates import secant
from experiments.two_records import forward, sample

GROUPS = np.array(list(combinations(range(16), 4)))
COMPARATORS = [1, 6, 7, 8]


class Comparison:
    """State and response after low and high ninth values, keeping both prefix orders."""

    def __init__(self, w, q):
        self.w = w
        self.read = w.Wo[q.a]-w.Wo[q.b]
        self.weight = q.weights()/q.weights().sum()
        self.rise = q.suffix[3, :, 0] < q.suffix[3, :, 1]
        self.last = q.suffix[[0, 1], None, :, 1, None].swapaxes(0, 1)*w.Wi
        h8 = advance(w, np.zeros((*q.prefix.shape[:2], 16)), q.prefix)
        self.state = advance(w, h8[None], q.suffix[[0, 2], None, :, :1])
        self.delta = self.state[0]-self.state[1]
        self.pre = self.state @ w.Wh.T
        self.low, self.high = map(self.response, self.pre)
        self.loss = self.low-self.high
        self.total = self.weight @ self.loss
        self.logits = forward(w, q)
        f = q.margins(self.logits)
        np.testing.assert_allclose(self.loss, f[1]-f[0]+f[2]-f[3], atol=1e-10)
        last_two = 8+q.suffix[3].argmin(-1)
        self.y = np.stack([[q.a, last_two], [q.b, last_two]])
        self.chosen = self.logits[:, 2:].argmax(-1)

    def response(self, pre):
        v = (pre[:, None]+self.last).clip(min=0)
        return ((v[0, 1]-v[1, 1]-v[0, 0]+v[1, 0])*self.read).sum(-1)/2

    def credits(self):
        """Split the change of a product using endpoint averages of each other factor."""
        d = (self.state[:, 0]-self.state[:, 1])/2
        slopes = secant((self.pre[:, :, None]+self.last).swapaxes(0, 1))
        k = slopes[:, 1]-slopes[:, 0]
        send = ((k.mean(0)*self.read) @ self.w.Wh)*(d[0]-d[1])
        receive = (k[0]-k[1])*self.read*(d.mean(0) @ self.w.Wh.T)
        np.testing.assert_allclose(send.sum(1)+receive.sum(1), self.loss, atol=1e-10)

        # A second attribution uses secants across ninth inputs instead of across prefix orders.
        slopes = secant(self.pre[:, :, None]+self.last)
        path = ((slopes[:, 1]-slopes[:, 0])*self.read @ self.w.Wh)*self.delta
        line = (path[0]-path[1])/2
        np.testing.assert_allclose(line.sum(1), self.loss, atol=1e-10)
        return self.weight @ send, self.weight @ line

    def adjustment(self, ids):
        return self.delta[..., ids] @ self.w.Wh[:, ids].T

    def gain(self, ids):
        return self.weight @ (self.response(self.pre[1]+self.adjustment(ids))-self.high)/self.total

    def select(self):
        def best(v):
            return np.sort(np.argsort(-v)[:4])

        rms = np.sqrt(np.einsum("ijnk,n->k", self.state**2, self.weight)/4).clip(min=1e-20)
        energy = self.weight @ ((self.delta/rms)**2).mean(0)
        send, line = self.credits()
        single = np.array([self.gain([i]) for i in range(16)])
        groups = np.array([self.gain(ids) for ids in GROUPS])
        sets = dict(S=best(send), I=best(line), R=best(self.w.Wi**2*self.w.Wo[:8].var(0)),
                    B=best(single), U=GROUPS[groups.argmax()], E=best(energy))
        return sets, rms

    def edit(self, ids):
        change = self.adjustment(ids)
        high = self.pre[1]+change
        gain = self.response(high)-self.high
        remove = self.low-self.response(self.pre[0]-change)
        after = ((high[:, None]+self.last).clip(min=0) @ self.w.Wo.T).argmax(-1)
        effect = ((after == self.y).astype(int)-(self.chosen == self.y)).mean(0)
        changed = (after != self.chosen).mean(0)
        r = self.rise
        return np.stack([self.loss, gain, remove, (self.loss-gain)**2, self.loss**2,
                         *effect, *changed, gain*r, self.loss*r, gain*~r, self.loss*~r]) @ self.weight

    def matched(self, ids, rms, draws):
        """Equal joint length over both prefix orders by shrinking each edit to the shorter one."""
        size = ((self.delta/rms)**2).sum(0)

        def norm(ii):
            return np.sqrt(size[:, ii].sum(1))

        def shrink(change, length, radius):
            f = np.divide(radius, length, out=np.zeros_like(radius), where=length > 0)
            return change*f[:, None]

        v0 = norm(ids)
        full = np.sqrt(size.sum(-1))
        a = self.adjustment(ids)
        out = []
        for other in draws:
            v1 = norm(other)
            r = np.minimum(v0, v1)
            grp = [shrink(a, v0, r), shrink(self.adjustment(other), v1, r),
                   shrink(self.pre[0]-self.pre[1], full, r)]
            gains = np.stack([self.response(self.pre[1]+v)-self.high for v in grp])
            err = (self.loss-gains)**2
            out.append(np.r_[gains @ self.weight, err @ self.weight, self.weight @ r])
        return np.mean(out, 0)


def show(row):
    num, gain, removed, err, base, l, h, cl, ch, rr, dr, rf, df = row
    return np.array([gain/num, removed/num, np.sqrt(err/base), l, h, cl, ch, rr/dr, rf/df])


def progress():
    print("step count, PCG64 854020/21, 4096 prefixes each. Low response, high response, "
          "suppression, earlier share, negative Wi share, example comparator share, earlier share by panel")
    data = [sample(seed, 4096) for seed in (854020, 854021)]
    for name in [*SEEDS, "example"]:
        for step in ([None] if name == "example" else SEQS):
            w = load(name) if step is None else checkpoint(name, step)
            rows = []
            for q in data:
                a = Comparison(w, q)
                send, _ = a.credits()
                rows.append([a.weight @ a.low, a.weight @ a.high, send.sum(),
                             send[w.Wi < 0].sum(), send[COMPARATORS].sum()])
            low, high, *credit = np.mean(rows, 0)
            split = [r[2]/(r[0]-r[1]) for r in rows]
            print(name, "-" if step is None else step//1024,
                  *np.round([low, high, 1-high/low, *(credit/(low-high)), *split], 6))


def transfer():
    dev = sample(854030, 1024)
    draws = GROUPS[np.random.default_rng(854033).choice(len(GROUPS), 64, replace=False)]
    tests = [sample(s, 8192) for s in (854031, 854032)]
    print("PCG64 development 854030 n=1024, tests 854031/32 n=8192 each, 64 random sets 854033")
    print("set ids restoration reverse nrmse delta_accuracy_HL HH changed_HL HH "
          "rising falling restoration_by_panel")
    for name in NAMES:
        w = load(name)
        sets, rms = Comparison(w, dev).select()
        panels = [Comparison(w, q) for q in tests]
        if name == "example":
            assert np.array_equal(sets["S"], COMPARATORS)
        for method, unit in sets.items():
            mat = np.stack([p.edit(unit) for p in panels])
            print(name, method, unit, *show(mat.mean(0)).round(4),
                  "rep", *[round(show(j)[0], 4) for j in mat])
        r = np.stack([[p.edit(unit) for unit in draws] for p in panels]).mean(0)
        print(name, "random", *np.round(np.mean([show(j) for j in r], axis=0), 4))
        for key in ["I", "S"]:
            c = np.mean([p.matched(sets[key], rms, draws) for p in panels], 0)
            base = np.mean([p.weight @ (p.loss*p.loss) for p in panels])
            total = np.mean([p.total for p in panels])
            print(name, key, "matched target random all nrmse distance",
                  np.round(c[:3]/total, 4), np.sqrt(c[3:6]/base).round(4),
                  c[-1].round(3), "diff", np.round((c[0]-c[1])/total, 4))


if __name__ == "__main__":
    progress()
    transfer()
