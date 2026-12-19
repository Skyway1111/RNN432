"""Which last-step gates change the order of two earlier positions?
Finding: research/findings/reversal.md
"""
import numpy as np

from az.model import NAMES, load
from az.zoo import SEEDS, checkpoint
from experiments.reversal import advance, cases, estimate, wins


def secant(z):
    """ReLU slope between the two prefix orders at each suffix and neuron."""
    upper, lower = np.maximum(*z), np.minimum(*z)
    return np.divide(upper, upper - lower, out=(lower > 0).astype(float), where=(lower <= 0) & (upper > 0))


def audit(w, q):
    weight = q.mass.min(0)
    a, b = q.target[0]
    h = advance(w, np.zeros((*q.prefix.shape[:-1], len(w.Wi))), q.prefix)
    pre = (h @ w.Wh.T)[:, None] + q.suffix[None] * w.Wi
    final = np.maximum(pre, 0)
    logits = final @ w.Wo.T
    delta = final[0] - final[1]
    high, low = secant(pre)
    change = high - low
    assert (change * np.sign(w.Wi) >= -1e-12).all()
    read = w.Wo[a] - w.Wo[b]
    interaction = (delta[0] - delta[1]) * read
    np.testing.assert_allclose(interaction, read * change * ((h[0] - h[1]) @ w.Wh.T), atol=1e-9)
    np.testing.assert_allclose(interaction.sum(1), wins(logits, q.target)[0].sum((0, 1)), atol=1e-9)
    credit = (read * change * (weight / weight.sum())[:, None]).T @ (h[0] - h[1]) * w.Wh
    mean = np.average(interaction, weights=weight, axis=0)
    np.testing.assert_allclose(credit.sum(1), mean, atol=1e-9)

    pos = w.Wi > 0
    spread = w.Wo[:-1].var(0)
    bound = w.Wi**2 * spread
    fraction = bound[pos].sum() / bound.sum()
    positive = fraction > 0.5
    group = pos == positive
    share = mean[group].sum() / mean.sum()

    def accuracy(z):
        margin, ok = wins(z, q.target)
        return np.stack([margin > 0, ok]).mean(1)

    # Average the selected final activations between orders, separately on each branch.
    lost = (delta[..., group] @ w.Wo[:, group].T) / 2
    edit = np.stack([lost, -lost])
    base = accuracy(logits)
    drop = base - accuracy(logits - edit)
    sham = np.zeros_like(drop)
    for i in range(1, len(w.Wo) - 1):
        rotated = edit.copy()
        rotated[..., :-1] = np.roll(edit[..., :-1], i, axis=-1)
        sham += base - accuracy(logits - rotated)
    sham /= len(w.Wo) - 2
    effect = (drop[0, 0] - drop[0, 1]) * (1 if positive else -1)
    diff, se = estimate(weight, effect)
    stats, _ = estimate(weight, np.stack([base, drop, sham]))
    values = [fraction, share, pos.mean(), spread[pos].sum() / spread.sum(), diff, se, *stats.ravel()]
    return values, mean, credit


def report(name, w, q):
    values, mean, credit = audit(w, q)
    i, j = np.unravel_index(np.argmax(credit), credit.shape)
    print(name, *(f'{v:.5f}' for v in values), f'{j}->{i}', f'{credit[i,j]:.5f}', '|', *(f'{v:.4f}' for v in mean))


if __name__ == '__main__':
    seed, count = 94216, 8192
    print(f'{count} shared Gaussian prefixes, NumPy seed {seed}, weighted by min(H,L)')
    print('model positive_bound_fraction chosen_I_fraction positive_count_fraction positive_readout_variance_fraction '
          'predicted_minus_other_pair_drop SE | base, drop, sham (each pairH pairL fullH fullL) | '
          'largest_signed_edge mean | mean I by receiving neuron')
    q = cases(2, 1, seed, count)
    for s in SEEDS:
        report(f'4x3-s{s}', checkpoint(s, 2**30, (4, 3)), q)
    q = cases(9, 1, seed, count)
    for model in NAMES:
        report(model, load(model), q)
    for e in range(22, 30):
        report(f's2-2^{e}', checkpoint(2, 2**e), q)
