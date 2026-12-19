"""Hash-pinned ARC definitions for independent stock checks. No held files."""
import ast
from functools import cache
import inspect
from types import SimpleNamespace
from urllib.request import urlopen

from recipe import BASE, CACHE, DEV, END, digest, filehash, initial, np, rates, th, zoo

ARC = '4433f505a90e85a37d35d34f80f6cccf4a37cef4'
SOURCES = {
    'training': 'ee437fae59ae9409ba415f3835c14ee55399be3c81f5901c0f7777587d092bcb',
    'architectures': 'ee89533b888742cd758322e2d9c4ef2c9543b065d47d1cb6f36d557b47ea378c',
    'tasks': '0fa51bc7306f6fe4cdc1272a7fcc4abb347f77179828574025cdb3cf665dfe96',
}


@cache
def arc():
    scope = dict(th=th)
    names = ('OneLayerRNN', 'DistRNN', 'lr_mult_schedule', 'train', 'task_2nd_argmax')
    for stem, expected in SOURCES.items():
        path = CACHE / (stem + '.py')
        if not path.exists():
            url = f'https://raw.githubusercontent.com/alignment-research-center/alg-zoo/{ARC}/alg_zoo/{path.name}'
            with urlopen(url, timeout=15) as src:
                path.write_bytes(src.read())
        assert filehash(path) == expected
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body if getattr(node, 'name', '') in names]
        exec(compile(tree, str(path), 'exec'), scope)
    return SimpleNamespace(**{k: scope[k] for k in names})


def stock_init(seed):
    with th.random.fork_rng(devices=[]):
        th.random.default_generator.manual_seed(int(seed))
        return arc().DistRNN(hidden_size=16, seq_len=10, bias=False)


def multiplier(t, warm):
    return arc().lr_mult_schedule(t, n_steps=END, warmup_steps=warm, decay_min_mult=.01)


def check():
    print('ARC', ARC, SOURCES)
    sig = inspect.signature(arc().train).parameters
    for k, v in dict(lr_base=.04, weight_decay=.001, lr_warmup_steps=BASE, lr_decay_min_mult=.01,
                     batch_size=1024, n_train=2**30, bias=False).items():
        assert sig[k].default == v
    for i, w in enumerate(initial(range(5))[:, 0]):
        assert np.array_equal(w, np.concatenate([p.ravel() for p in zoo.checkpoint(i, 0)]))
    for seed, w in enumerate(initial(range(DEV, DEV+8))[:, 0], DEV):
        assert np.array_equal(w, zoo.flat(stock_init(seed)))
    print("exact initial W for all 5 public starts and 8 fresh development starts")
    for warm in [BASE, 8192, 32768]:
        ref = np.fromiter((.04/16**.5 * multiplier(t, warm) for t in range(END)), dtype='f')
        assert np.array_equal(rates(warm), ref)
        print('exact FP32 rates', warm, len(ref), digest(ref))


if __name__ == '__main__':
    check()
