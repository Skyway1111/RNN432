"""Matched stock CUDA ARC training, gradients, and independent RNG on development only."""
from time import monotonic

from check import arc, multiplier, stock_init
from recipe import BASE, DEV, END, HERE, THRESHOLDS, digest, initial, np, th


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

    def step(self, t, x, force=None):
        ref = th.randn(1024,10, generator=self.rng, device='cuda')
        assert th.equal(ref, x) and self.rng.get_offset() == 4*(t+1)
        loss = th.nn.functional.cross_entropy(self.net(ref.to(self.net.device)),
                                               arc().task_2nd_argmax(ref).to(self.net.device))
        loss.backward()
        grad = th.cat([p.grad.ravel() for p in self.net.parameters()])
        if force is not None:
            th.nn.utils.vector_to_parameters(force, [p.grad for p in self.net.parameters()])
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


def compare(tr, stock, t, *, replay=False, matched=False):
    if not replay:
        tr.advance(1)
    got = tr.state()
    rows = [s.step(t, tr.x[i], tr.w.grad[i] if matched else None) for i,s in enumerate(stock)]
    q, loss, grad = map(np.stack, zip(*rows))
    err = np.abs(got-q).max(axis=2)
    ce = abs(tr.loss.mean(1).cpu().numpy() - loss)
    rel = np.linalg.norm(tr.w.grad.cpu().numpy()-grad, axis=1) / np.linalg.norm(grad, axis=1)
    v_rel = np.linalg.norm(got[:,2]-q[:,2], axis=1) / np.linalg.norm(q[:,2], axis=1)
    return np.column_stack((err, ce, rel, v_rel))


def prefix(Chain, seeds, warm, steps):
    tr = Chain(seeds, warm, measure=True)
    start = initial(seeds)
    tr.start(start)
    stock = [Stock(seed, warm) for seed in seeds]
    results = []
    for t in range(steps):
        results.append(compare(tr, stock, t))
        if t+1 in (1,2,8,32,64,128,256):
            print("through", t+1, "worst W m v CE grad-rel v-rel", np.max(results, axis=(0,1)))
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
    errors, controls = [], []
    tic = monotonic()
    for t in (0, 1, 16383, 16384, 65536, 524288, END-1):
        tr.advance(t-tr.age)
        src = tr.state()
        stock = [Stock(s, BASE, z, t) for s,z in zip(seeds, src)]
        err = compare(tr, stock, t)
        print("t", t, "worst W m v CE grad-rel v-rel", err.max(0), "elapsed", round(monotonic()-tic,3))
        errors.append(err)
        def fresh(device='cuda'):
            return [Stock(s, BASE, z, t, device) for s,z in zip(seeds, src)]
        same = compare(tr, fresh(), t, replay=True, matched=True)
        cpu = compare(tr, fresh('cpu'), t, replay=True)
        with th.backends.cudnn.flags(enabled=True, deterministic=True, allow_tf32=False):
            strict = compare(tr, fresh(), t, replay=True)
        controls.append([same, cpu, strict])
        print('matched-gradient CUDA W m v, CPU, no-TF32 CUDA')
        print(same.max(0)[:3], cpu.max(0), strict.max(0))
    errs = np.concatenate(errors)
    print("local grad-rel median max", np.median(errs[:,4]), errs[:,4].max(),
          "local errors SHA256", digest(errs), "terminal state SHA256", digest(tr.state()))
    print("overall primary", errs.max(0), "excursions", (errs[:,:4]>=THRESHOLDS).sum(0))
    print("exploratory matched, CPU, CUDA no-TF32 maxima", np.max(controls, axis=(0,2)))
    passed = [*np.all(errs[:,:4] < THRESHOLDS, axis=0), np.median(errs[:,4]) < 1e-4,
              errs[:,4].max() < .03]
    print("registered W m v CE median-grad max-grad", np.array(passed))
    controls = np.stack(controls)
    assert not controls[:,0,:,1:3].any(), "same gradients must give identical m,v"
    raw = dict(errors=np.stack(errors), controls=controls, seeds=seeds,
               t=np.array([0,1,16383,16384,65536,524288,END-1]))
    path = HERE / 'development.npz'
    if path.exists():
        with np.load(path) as z:
            for key, data in raw.items():
                assert np.array_equal(z[key], data), key
        print("development replay exact")
    else:
        np.savez(path, **raw)
    return all(passed)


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
    assert all(results[:3])
    if not all(results):
        print("REFUTED joint numerical prediction, retained all seeds")
