"""Production streams. No reload for S, G, or the P continuation."""
import sys
import time
from base import Paired, Stock, BASE, END, HERE, np, th, setup, memory, digest, train

AGES = [0,1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16383,16384,
        16385,32768,65536,131072,262144,524288,786432,END]
CACHE = HERE / '.cache'


def scramble(s, g, seed):
    """Independent signs, preserving absolute per-coordinate dose as FP32 allows."""
    rng = np.random.default_rng(seed)
    d = g.astype(float) - s
    changed = d * rng.choice([-1,1], d.shape)
    changed[2] = np.where(s[2] + changed[2] < 0, np.abs(d[2]), changed[2])
    return (s + changed).astype('f')


def save(path, **kw):
    if path.exists():
        with np.load(path) as old:
            for key,a in kw.items():
                assert np.array_equal(old[key],a), (path,key)
        print('exact rerun', path.name)
    else:
        np.savez(path, **kw)


def pair(seed, stop):
    a = Paired(seed)
    series = {}
    start = time.monotonic()
    t = 0
    for age in AGES:
        if age > stop:
            break
        for k in range(t,age):
            a.step(k)
        t = age
        series[t] = a.states(t)
        if t in (BASE,65536,END) or t >= 131072:
            np.savez(CACHE / f'progress-{seed}.npz', t=np.array(list(series)),
                     sg=np.stack(list(series.values())),audit=a.errors.cpu().numpy())
            print('S,G', seed, t, 'x y clock errors and signed-zero count', a.errors.tolist(),
                  'seconds', round(time.monotonic()-start,2), 'hash', digest(series[t]))
    return series


def perturb(seed, series, stop):
    tic = time.monotonic()
    p = Stock(seed)
    rng = th.cuda.default_generators[0]
    out = {}
    t = 0
    for age, (s,g) in series.items():
        if age > stop:
            break
        for j in range(t,age):
            x,y = p.step()
            assert p.sch.last_epoch == j+1 and rng.get_offset() == 4*(j+1)
        if age:
            assert th.equal(x, train.stock_x(seed,age-1))
        pt = p.state(age).cpu().numpy()
        if age <= 64:
            assert np.array_equal(pt,s)
        if age == 64:
            expected = scramble(s,g,5553000+seed%1000)
            p.substitute(th.as_tensor(expected, device='cuda'))
            pt = p.state(age).cpu().numpy()
            assert np.array_equal(pt,expected) and np.all(pt[2]>=0)
        out[age] = pt
        t = age
    print('P',seed,t,'seconds',round(time.monotonic()-tic,2),'hash',digest(out[t]))
    return out


def main():
    setup()
    job = sys.argv[1]
    start = time.monotonic()
    if job == 'quick':
        test = pair(5550001,128)
        perturb(5550001,test,128)
        assert np.array_equal(test[128],pair(5550001,128)[128])
        print('exact repeat through 128')
    else:
        assert job == 'main'
        lo,hi = map(int,sys.argv[2:4])
        for i in range(lo,hi):
            seed = 5551000+i
            stop = 65536 if i<3 else BASE
            run = pair(seed,END//2 if i==0 else stop)
            p = perturb(seed,run,stop)
            save(CACHE / f'main-{seed}.npz', t=np.array(list(run)), sg=np.stack(list(run.values())),
                 p=np.stack(list(p.values())))
            print('elapsed',round(time.monotonic()-start,2))
    memory()


if __name__ == '__main__':
    main()
