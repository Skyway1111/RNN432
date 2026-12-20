from base import Paired, setup, memory, upstream, digest, np, time, BASE, END, rates, multiplier

setup()
seed = 5550000
n = 1024
a = Paired(seed, 4)
for t in range(64):
    a.step(t)
w = a.states(64)
print('through 64 errors x y clock', a.errors.tolist(), 'max W m v', abs(w[0]-w[1]).max(1))
raw = upstream(seed, 64)
print('upstream train exact?', np.array_equal(raw,w[0,0]), digest(raw))
assert np.array_equal(raw,w[0,0])
ref = np.fromiter((.04/16**.5*multiplier(t, BASE) for t in range(END)), dtype='f')
assert np.array_equal(ref, rates(BASE))
print('all FP32 rates match',digest(ref))
for mode in ('paired','stock','grouped'):
    a = Paired(seed)
    tic = time.monotonic()
    if mode == 'paired':
        for t in range(n):
            a.step(t)
        a.states(n)
    elif mode == 'stock':
        for t in range(n):
            a.s.step()
        a.s.state(n)
    else:
        a.g.advance(n)
        a.g.state()
    print(mode, n, time.monotonic()-tic)
memory()
