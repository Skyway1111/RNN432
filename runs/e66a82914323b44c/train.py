"""One model per independent seed. Batched kernels, no reduction across models."""
from functools import cache
import resource
import sys

from recipe import BASE, DEV, END, HERE, np, rates, th


@cache
def draw_kernel():
    inc = th.__path__[0] + "/../nvidia/curand/include"
    return th.cuda._compile_kernel((HERE / 'draw.cu').read_text(), 'draw', cuda_include_dirs=[inc, "/usr/local/cuda/include/cccl"])


def draw(seeds, t):
    x = th.empty((len(seeds), 1024, 10), device='cuda')
    draw_kernel()(grid=(40,len(seeds),1), block=(256,1,1), args=[seeds, t, x])
    return x


def stock_x(seed, t):
    g = th.Generator(device='cuda').manual_seed(int(seed))
    g.set_offset(4*int(t))
    x = th.randn(1024, 10, generator=g, device='cuda')
    assert g.get_offset() == 4*(t+1)
    return x


def test_draw():
    a = th.arange(DEV+100, DEV+104, device='cuda')
    for t in (0, 1, 16383, 65536, 524288, END-1):
        x = draw(a, th.tensor([t], device='cuda'))
        ref = th.stack([stock_x(i, t) for i in range(DEV+100, DEV+104)])
        print("draw step", t, "different", int((x != ref).sum()), "max", (x-ref).abs().max().item())
        assert th.equal(x, ref)


@cache
def backward():
    return th.cuda._compile_kernel((HERE / 'grad.cu').read_text(), 'backward')


class Chain:
    def __init__(self, seeds, warm=BASE, measure=False):
        self.n = n = len(seeds)
        self.seeds = th.as_tensor(seeds.copy(), device='cuda')
        if measure:
            assert min(seeds) >= DEV and max(seeds) < DEV+10000
        self.w = th.nn.Parameter(th.zeros(n, 432, device='cuda'))
        self.t = th.zeros(1, dtype=th.long, device='cuda')
        self.lr = th.zeros((), device='cuda')
        self.rates = th.tensor(rates(warm), device='cuda')
        self.loss = th.empty((n if measure else 0, 1024), device='cuda')
        self.opt = th.optim.AdamW([self.w], lr=self.lr, weight_decay=.001, foreach=True, capturable=True)
        assert self.opt.defaults['betas'] == (.9,.999) and self.opt.defaults['eps'] == 1e-8
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for _ in range(3):
                self.step()
        th.cuda.current_stream().wait_stream(stream)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph, stream=stream):
            self.step()
        self.done = th.cuda.Event(blocking=True)
        self.opt_state = self.opt.state[self.w]

    def step(self):
        self.lr.copy_(self.rates.gather(0, self.t).squeeze())
        self.x = draw(self.seeds, self.t)
        target = self.x.reshape(-1,10).argsort(-1)[:, -2].contiguous()
        tmp = th.empty((self.n,64,27,16), device='cuda')
        backward()(grid=(64,self.n,1), block=(256,1,1),
                   args=[self.x, self.w.detach(), target, tmp, self.loss, int(bool(len(self.loss)))])
        p = tmp.sum(1)
        self.w.grad = th.cat((p[:,0], p[:,1:17].transpose(1,2).flatten(1), p[:,17:].flatten(1)), 1)
        self.opt.step()
        self.t.add_(1)

    def tensors(self):
        return self.w.detach(), self.opt_state['exp_avg'], self.opt_state['exp_avg_sq']

    def start(self, state, t=0):
        assert state.shape == (self.n,3,432) and state.dtype == np.float32
        self.t.fill_(t)
        self.opt_state['step'].fill_(t)
        for z, src in zip(self.tensors(), th.as_tensor(state.copy(), device='cuda').unbind(1)):
            z.copy_(src)
        self.age = t

    def advance(self, count):
        assert 0 <= count <= END-self.age
        replay = self.graph.replay
        for k in range(0, count, 256):
            for _ in range(min(count-k, 256)):
                replay()
            self.done.record()
            self.done.synchronize()
        self.age += count

    def state(self):
        assert self.t.item() == self.opt_state['step'].item() == self.age
        if self.age:
            assert self.lr.item() == self.rates[self.age-1].item()
        return th.stack(self.tensors(), 1).cpu().numpy()


def main():
    th.backends.cudnn.benchmark = False
    th.backends.cudnn.deterministic = True
    props = th.cuda.get_device_properties(0)
    th.cuda.set_per_process_memory_fraction(min(.6, 2**31 / props.total_memory))
    print("torch", th.__version__, "CUDA", th.version.cuda, props.name, "threads", th.get_num_threads())
    if sys.argv[1] in ('smoke', 'dev'):
        test_draw()
        from development import validate
        validate(Chain, stock_x, full=sys.argv[1] == 'dev')
        if sys.argv[1] == "smoke":
            from acquire import smoke
            smoke(Chain, stock_x)
    else:
        from acquire import train
        train(Chain, stock_x, *sys.argv[1:])
    th.cuda.synchronize()
    print("peak CUDA reserved MiB", th.cuda.max_memory_reserved()/2**20,
          "peak RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__ == "__main__":
    main()
