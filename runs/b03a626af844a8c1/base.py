"""Paired trajectories on the original CUDA streams."""
import functools
import inspect
import resource
import sys
import time
from contextlib import nullcontext
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / '.cache'))
import train
from check import ARC, SOURCES, arc, multiplier
from recipe import BASE, END, digest, initial, np, rates, th

CE = th.nn.functional.cross_entropy
CUDA = 'cuda'


def setup():
    th.backends.cudnn.benchmark = False
    th.backends.cudnn.deterministic = True
    dev = th.cuda.get_device_properties(0)
    th.cuda.set_per_process_memory_fraction(min(.5, 2**31/dev.total_memory))
    print('torch', th.__version__, 'CUDA', th.version.cuda, dev.name, 'TF32 cuDNN, matmul',
          th.backends.cudnn.allow_tf32, th.backends.cuda.matmul.allow_tf32,
          'deterministic cuDNN', th.backends.cudnn.deterministic)
    print('ARC', ARC, SOURCES)
    sig = inspect.signature(arc().train).parameters
    for k, v in dict(lr_base=.04, weight_decay=.001, lr_warmup_steps=BASE,
                     lr_decay_min_mult=.01, batch_size=1024, n_train=2**30, bias=False).items():
        assert sig[k].default == v
    assert th.get_default_dtype() == th.float32
    assert th.get_num_threads() == 1


def memory():
    th.cuda.synchronize()
    print('peak CUDA reserved MiB', th.cuda.max_memory_reserved()/2**20, 'peak RSS MiB',
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def flat(xs):
    return th.cat([p.detach().reshape(-1) for p in xs])


class Stock:
    """Same stream, operations and order as ARC train. No graph, logging or disk saves."""
    def __init__(self, seed):
        self.seed = int(seed)
        th.manual_seed(self.seed)
        mod = arc()
        self.net = mod.DistRNN(hidden_size=16, seq_len=10, bias=False).to(CUDA)
        self.params = list(self.net.parameters())
        self.opt = th.optim.AdamW(self.params, lr=.04/16**.5, weight_decay=.001)
        schedule = functools.partial(mod.lr_mult_schedule, n_steps=END, warmup_steps=BASE,
                                     decay_min_mult=.01)
        self.sch = th.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda=schedule)
        self.task = mod.task_2nd_argmax
        assert th.cuda.default_generators[0].get_offset() == 0

    def step(self, observe=False):
        x = th.randn(1024, 10, dtype=self.net.dtype, device=self.net.device)
        y = self.task(x)
        logits = self.net.forward(x)
        loss = CE(logits, y)
        accuracy = (logits.argmax(dim=-1) == y).float().mean()
        loss.backward()
        if observe:
            self.grad = flat(p.grad for p in self.params)
            self.loss = loss.detach()
        self.opt.step()
        self.sch.step()
        self.opt.zero_grad()
        return x, y

    def state(self, t):
        assert self.sch.last_epoch == t and th.cuda.default_generators[0].get_offset() == 4*t
        w = flat(self.params)
        if t == 0:
            return th.stack([w, th.zeros_like(w), th.zeros_like(w)])
        states = [self.opt.state[p] for p in self.params]
        assert all(s['step'].item() == t for s in states)
        return th.stack([w, flat(s['exp_avg'] for s in states),
                         flat(s['exp_avg_sq'] for s in states)])

    def substitute(self, state):
        for row, parts in zip(state, [self.params, *[[self.opt.state[p][key] for p in self.params]
                                                     for key in ('exp_avg', 'exp_avg_sq')]]):
            for a, b in zip(parts, row.split([p.numel() for p in self.params])):
                a.detach().copy_(b.reshape_as(a))


def grouped(seeds):
    # Retain the actual target tensor used in the captured graph for the input audit.
    original = train.backward
    kernel = original()
    def trace(**kw):
        nonlocal target
        target = kw['args'][2]
        kernel(**kw)
    target = None
    try:
        train.backward = lambda: trace
        g = train.Chain(np.asarray(seeds))
    finally:
        train.backward = original
    g.target = target.view(-1, 1024)
    g.start(initial(seeds))
    return g


@cache
def audit_kernel():
    return th.cuda._compile_kernel("""
    extern "C" __global__ void audit(const int *a, const int *b,
       const long long *y, const long long *z, const long long *clock,
       const float *step, const float *lr, int t, double expected, int *errors) {
       int j=blockIdx.x*blockDim.x+threadIdx.x;
       if(a[j]!=b[j]) atomicAdd(errors+((a[j]|b[j])==(-2147483647-1) ? 3 : 0), 1);
       if(j<1024 && y[j]!=z[j]) atomicAdd(errors+1, 1);
       if (j==0 && (*clock!=t+1 || *step!=t+1 || *lr!=float(expected)))
           atomicAdd(errors+2, 1);
    }""", 'audit')


class Paired:
    def __init__(self, seed, n=1):
        self.g = g = grouped(range(seed,seed+n))
        self.s = s = Stock(seed)
        assert th.equal(s.state(0), th.stack(g.tensors(), 1)[0])
        self.audit = audit_kernel()
        self.args = [g.t, g.opt_state['step'], g.lr]
        self.errors = th.zeros(4, dtype=th.int, device=CUDA)

    def step(self, t, observe=False):
        s, g = self.s, self.g
        assert s.sch.last_epoch == t
        lr = s.opt.param_groups[0]['lr']
        x, y = s.step(observe)
        g.graph.replay()
        g.age += 1
        self.audit(grid=(40,1,1), block=(256,1,1),
                   args=[x,g.x,y.contiguous(),g.target,*self.args,t,lr,self.errors])

    def states(self, t):
        assert not self.errors[:3].any().item(), self.errors
        assert self.g.age == t
        return np.stack([self.s.state(t).cpu().numpy(), self.g.state()[0]])


def upstream(seed, stop):
    """Execute pinned train itself to the first requested checkpoint with IO stubbed."""
    class Done(Exception):
        pass
    class NoLog:
        def __init__(self, *a): pass
        def stage(self, *a): pass
        def log(self): pass
    def observe(net, name):
        nonlocal w
        if int(name.split('_')[-2]) == stop*1024:
            w = flat(net.parameters())
            raise Done
    w = None
    fn = arc().train
    fn.__globals__.update(functools=functools, torch_device=lambda:th.device(CUDA),
                          DistTransformer=None, ScalarRNN=None, ScalarTransformer=None,
                          task_registry={'runner': (arc().task_2nd_argmax,'continuous','dist')},
                          time=time, Logger=NoLog, save_model=observe, nullcontext=nullcontext)
    try:
        fn('runner', hidden_size=16, seq_len=10, seed=seed, checkpoints=20)
    except Done:
        return w.cpu().numpy()
    raise AssertionError("checkpoint not visited")
