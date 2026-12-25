"""usage: swap.py OUT PAIRS START [START ...]
Exchange the units on which two random siblings disagree at 6,144, with exchanges that should not carry the disagreement.
Everything here is chosen from weights at 6,144. No outcome is read."""
import sys

from common import *

AGE, BAR = 6144, 0.1


def mask(units):
    return np.logical_or.reduce([unit(u) for u in units]) if len(units) else np.zeros(432, bool)


def give(host, donor, units):
    w, m = host.copy(), mask(units)
    w[:, m] = donor[:, m]
    return w


def design(S, act, start, pairs):
    """Disjoint random pairs. For each: forked units, the most forked one, equally many agreeing units, same-side donors."""
    g = np.random.default_rng([5808000, start])
    o = g.permutation(len(act))
    out = []
    for a, b in o[: 2 * pairs].reshape(-1, 2):
        d = np.abs(act[a] - act[b])
        top = int(d.argmax())
        group = np.where(d > BAR)[0]
        calm = np.argsort(d + 1e-6 * g.random(16))[: max(len(group), 1)]
        calm = calm[~np.isin(calm, group)]
        twin = []
        for h in (a, b):
            c = np.array([k for k in range(len(act)) if k not in (a, b)])
            far = np.linalg.norm(S[c] - S[h], axis=1)
            goal = np.linalg.norm(S[a] - S[b])

            def same(U):
                # Agrees with the host on every forked unit, and is as foreign to it overall as the opposite donor.
                miss = np.abs(act[c][:, U] - act[h][U]).max(1)
                return int(c[np.where(miss <= max(BAR / 2, miss.min()), abs(far - goal), np.inf).argmin()])

            twin.append((same([top]), same(group if len(group) else [top])))
        out.append(dict(a=int(a), b=int(b), d=d, top=top, group=group, calm=calm, twin=twin))
    return out


ARMS = ("intact", "top", "group", "calm units", "top, same side", "group, same side")


def build(S, p):
    arms = []
    for h, o, (c1, cg) in ((p["a"], p["b"], p["twin"][0]), (p["b"], p["a"], p["twin"][1])):
        arms += [S[h], give(S[h], S[o], [p["top"]]), give(S[h], S[o], p["group"]), give(S[h], S[o], p["calm"]), give(S[h], S[c1], [p["top"]]), give(S[h], S[cg], p["group"])]
    return arms


if __name__ == "__main__":
    out, n = sys.argv[1], int(sys.argv[2])
    for start in map(int, sys.argv[3:]):
        S = np.load(f"{out}/family-{start}.npz")["s6144"]
        act = activity(S[:, 0])
        P = design(S[:, 0], act, start, n)
        acc, _ = future([w for p in P for w in build(S, p)], start, 1, begin=AGE)
        np.savez(f"{out}/swap-{start}.npz", acc=acc.reshape(n, 2, len(ARMS), -1), pairs=[(p["a"], p["b"]) for p in P], top=[p["top"] for p in P], d=np.stack([p["d"] for p in P]), twin=[p["twin"] for p in P], act=act)
        print(start, "swapped", flush=True)
