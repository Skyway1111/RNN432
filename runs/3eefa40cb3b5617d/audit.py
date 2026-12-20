"""Reconstruct predictions with a separate input path, rank count and recurrence."""
import numpy as np
from cases import Prefix


def independent(net, later, rules, data, seed, outputs, shifts, p, known, support):
    from score import common
    rows = np.arange(len(data.p))
    x = data.full()
    q = data.counts[0]
    # Number of larger observations identifies a unique answer even before sorting.
    label = ((x[:, :, None] < x[:, None, :]).sum(2) == 1).argmax(1)
    np.testing.assert_array_equal(label, data.truth())
    alt = data.p.copy()
    first = alt.argmax(1)
    peak = alt[rows, first].copy()
    alt[rows, first] = -np.inf
    second = alt.argmax(1)
    alt[rows, first] = alt[rows, second]
    alt[rows, second] = peak
    np.testing.assert_array_equal(alt[:q], x[2:4*q:4, :-1])
    other = Prefix(net, alt)
    repeat = common(net, alt, other, rules, seed)[0]
    for name, value in repeat.items():
        np.testing.assert_array_equal(value, shifts[name])

    def hidden(prefix, model):
        h = np.zeros((len(prefix), len(model.a)))
        for token in prefix.T:
            h = np.maximum(0., np.einsum('ij,bj->bi', model.R, h)+np.outer(token, model.a))
        return h

    def drive(prefix, model):
        return np.einsum('ij,bj->bi', model.R, hidden(prefix, model))

    def verify(name, actual):
        np.testing.assert_allclose(actual, outputs[name], atol=2.e-9, rtol=1.e-10)
        np.testing.assert_array_equal(actual.argmax(1), outputs[name].argmax(1))

    v0, v1 = drive(data.p, net), drive(alt, net)
    mu0 = hidden(data.p, net)
    mu1 = hidden(alt, net)
    v = drive(x[:, :-1], net)+np.outer(x[:, -1], net.a)
    verify('W', np.maximum(v, 0.)@net.O.T)
    for name in ('tied', 'iidR', 'readout', 'single'):
        model = rules[name].edited(net)
        if name == 'single':
            live = np.maximum(0., hidden(x[:, :-1], net)@model.R.T+np.outer(x[:, -1], net.a))
        else:
            live = hidden(x, model)
        verify(name, live@model.O.T)
    for name, model in later.items():
        verify(name, hidden(x, model)@model.O.T)
    # Independent expression for the parameterized prediction.
    r = rules['P']
    raw = np.column_stack(((mu0+mu1)/2, np.abs(mu0-mu1), np.ones(len(mu0))))
    change = np.abs(v0-v1)*np.tanh(raw@r.beta)*r.dose
    np.testing.assert_allclose(change, shifts['P'], atol=1.e-10)
    cells = np.concatenate((np.repeat(change[:q], 4, axis=0), change[q:]))
    verify('P', np.maximum(0., v+cells)@net.O.T)
    # Each projected gate has identical order effect before and after for arbitrary tails.
    for arm in ('U', 'locked'):
        t = shifts[arm]
        for start, direction in ((peak, 1.), (alt[rows, first], -1.)):
            for gap in (1.e-9, .35, 10.):
                last = np.outer(start+direction*gap, net.a)
                a = np.maximum(0., v0+last+t)-np.maximum(0., v0+last)
                b = np.maximum(0., v1+last+t)-np.maximum(0., v1+last)
                np.testing.assert_allclose(a, b, atol=2.e-10)
    # Check the independent necessary order condition using all realized decisions.
    y = label[:4*q].reshape(-1,4)
    ii = np.arange(q)
    z = outputs['W'][:4*q].reshape(q,4,-1)
    pair = z[ii, :, y[:, 0]]-z[ii, :, y[:, 1]]
    bad = (pair[:, 0]-pair[:, 2] < -1.e-3) | (pair[:, 3]-pair[:, 1] < -1.e-3)
    if (abs(net.R).max() < 5 and not np.any(~known[y[:, 0],y[:, 1]])):
        assert not np.any(bad & support)
    print('independent prefix, symmetry, D on six tails, ranks and one-order forward checks', seed, len(x))
