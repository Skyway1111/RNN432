"""Matched stock CUDA ARC training, gradients, and independent RNG on development only."""
from time import monotonic

from check import arc, multiplier, stock_init
from recipe import BASE, DEV, END, THRESHOLDS, digest, initial, np, th


class Stock:
    def __init__(self, seed, warm, state=None, t=0, device='cuda'):
        self.net = stock_init(seed).to(device)
        self.opt = th.optim.AdamW(self.net.parameters(), lr=.04/16**.5, weight_decay=.001)
        self.opt.param_groups[0]['initial_lr'] = .01
        self.scheduler = th.optim.lr_scheduler.LambdaLR(
            self.opt, lambda j: multiplier(j, warm), last_epoch=t-1)
        self.rng = th.Generator(device='cuda').manual_seed(int(seed))
        self.rng.set_offset(4*int(t))
        if state is not None:
            i = 0
            for p in self.net.parameters():
                j = i + p.numel()
                w, m, v = th.tensor(state[:,i:j], device=device).reshape(3,*p.shape)
                p.detach().copy_(w)
                self.opt.state[p].update(step=th.tensor(float(t)), exp_avg=m, exp_avg_sq=v)
                i = j
        assert self.scheduler.last_epoch == t

    def step(self, t, x):
        ref = th.randn(1024,10, generator=self.rng, device='cuda')
        assert th.equal(ref, x) and self.rng.get_offset() == 4*(t+1)
        loss = th.nn.functional.cross_entropy(self.net(ref.to(self.net.device)),
                                               arc().task_2nd_argmax(ref).to(self.net.device))
        loss.backward()
        grad = th.cat([p.grad.ravel() for p in self.net.parameters()])
        self.opt.step()
        self.scheduler.step()
        self.opt.zero_grad()
        assert self.scheduler.last_epoch == t+1
        parts = []
        for p in self.net.parameters():
            st = self.opt.state[p]
            assert st['step'].item() == t+1
            parts.append(th.stack([p.detach(), st['exp_avg'], st['exp_avg_sq']]).flatten(1))
        return th.cat(parts, 1).cpu().numpy(), loss.item(), grad.cpu().numpy()


def compare(tr, stock, t):
    tr.advance(1)
    got = tr.state()
    q, loss, grad = map(np.stack, zip(*(s.step(t, x) for s,x in zip(stock, tr.x))))
    err = np.abs(got-q).max(axis=2)
    ce = abs(tr.loss.mean(1).cpu().numpy() - loss)
    rel = np.linalg.norm(tr.w.grad.cpu().numpy()-grad, axis=1) / np.linalg.norm(grad, axis=1)
    return np.column_stack((err, ce, rel))


def prefix(Chain, seeds, warm, steps):
    tr = Chain(seeds, warm, measure=True)
    start = initial(seeds)
    tr.start(start)
    stock = [Stock(seed, warm) for seed in seeds]
    results = []
    for t in range(steps):
        results.append(compare(tr, stock, t))
        if t+1 in (1,2,8,32,64,128,256):
            print("through", t+1, "worst W m v CE grad-rel", np.max(results, axis=(0,1)))
    errs = np.stack(results)
    print("prefix errors SHA256", digest(errs))
    other = Chain(seeds[::-1], warm)
    other.start(start[::-1])
    other.advance(steps)
    assert np.array_equal(other.state()[::-1], tr.state())
    print("reversed seeds, unmeasured path exact", steps, digest(tr.state()))
    return np.all(errs[:64,:,:4] < THRESHOLDS)


def local(Chain, seeds):
    tr = Chain(seeds, measure=True)
    tr.start(initial(seeds))
    errors = []
    tic = monotonic()
    for t in (0, 1, 16383, 16384, 65536, 524288, END-1):
        tr.advance(t-tr.age)
        src = tr.state()
        stock = [Stock(s, BASE, z, t) for s,z in zip(seeds, src)]
        err = compare(tr, stock, t)
        print("t", t, "worst W m v CE grad-rel", err.max(0), "elapsed", round(monotonic()-tic,3))
        errors.append(err)
    errs = np.concatenate(errors)
    print("local grad-rel median max", np.median(errs[:,4]), errs[:,4].max(),
          "local errors SHA256", digest(errs), "terminal state SHA256", digest(tr.state()))
    return (np.all(errs[:,:4] < THRESHOLDS) and np.median(errs[:,4]) < 1e-4
            and errs[:,4].max() < .03)


def validate(Chain, stock_x, full):
    print("TF32 cudnn matmul", th.backends.cudnn.allow_tf32, th.backends.cuda.matmul.allow_tf32)
    results = []
    seeds = np.arange(DEV, DEV+4)
    for i, warm in enumerate((BASE,8192,32768)):
        s = seeds if not i else np.arange(DEV+2*i+2, DEV+2*i+4)
        print("development", s, "warmup", warm)
        results.append(prefix(Chain, s, warm, (256 if not i else 64) if full else 8))
    if full:
        results.append(local(Chain, seeds))
    else:
        for n in (24, 96):
            s = np.arange(DEV+500, DEV+500+n)
            tr = Chain(s)
            tr.start(initial(s))
            tr.advance(64)
            tic = monotonic()
            tr.advance(1024)
            elapsed = monotonic() - tic
            print('pilot n seconds/1024 extrapolated seconds', n, elapsed, elapsed*1024)
            assert th.equal(tr.x, th.stack([stock_x(seed, tr.age-1) for seed in s]))
    print("bounds by test", results)
    assert all(results)
