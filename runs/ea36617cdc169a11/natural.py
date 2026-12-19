"""Four stages. Freeze every birth forecast, then measure the prefix, then lock suffix forecasts."""
import sys
import numpy as np

from az import tiny, overlap as o
from train import initial, train, early, NATIVE
from records import DEV, load, save
from predict import forecast

CUTS = np.array([0,64,128,256,384,512,640,768,896,1024,1280,1536,1792,2048,2304,2560,2816,
                 3072,3328,3584,3840,4096,5120,6144,7168,8192])
END = np.array([12288,16384,24576,32768,49152,65536])
CHECK = [512,1024,2048,3072,4096,8192]
MODELS = ["law", "centers", "bulk", "cold", "frozen"]


def blind():
    seed = np.arange(2380000,2380048) if DEV else np.arange(2382000,2382512)
    init = initial(seed)
    p = [init]
    for a,b in zip(CUTS, CUTS[1:]):
        if b > 4096:
            break
        p.append(early(p[-1],a,b))
    stops = np.r_[CUTS[CUTS>4096], END]
    forecasts = {}
    for model in MODELS:
        w, eligible, good = forecast(p[-1], 4096, stops, scheme=model)
        forecasts[model] = w
        forecasts[model+"_ok"] = good
    simple = {mode: tiny.forecast(init[:, 0], correction=mode) for mode in ("radial", "sector")}
    simple["teacher"] = tiny.forecast(init[:, 0])
    save("birth", seed=seed, prefix=np.stack(p,1), stops=stops, eligible=eligible, **forecasts, **simple)


def prefix():
    data = load("birth")
    seed, start = data["seed"], data["prefix"][:, 0]
    p, info = train(seed, start[:, None], 0, CUTS[1:], [NATIVE], 0)
    save("prefix", seed=seed, cuts=CUTS, state=np.concatenate([start[:, None], p[:, 0]],1))


def lock():
    data = load("prefix")
    forecasts = {}
    for t in CHECK:
        start = data["state"][:, list(CUTS).index(t)]
        for model in (MODELS if t == 8192 else ["law"]):
            k = model+str(t)
            w, enrolled, good = forecast(start, t, END, scheme=model)
            forecasts[k], forecasts[k+"_ok"], forecasts[k+"_enroll"] = w, good, enrolled
    save("locks", seed=data["seed"], stops=END, **forecasts)


def observe():
    data, pred = load("prefix"), load("locks")
    seed = data["seed"]
    np.testing.assert_array_equal(seed, pred["seed"])
    state = data["state"][:, -1]
    p, info = train(seed, state[:, None], CUTS[-1], END, [NATIVE], 1)
    save("ordinary", seed=seed, stops=END, state=p[:,0], info=info[:,0])


if __name__ == "__main__":
    {"blind":blind, "prefix":prefix, "lock":lock, "observe":observe}[sys.argv[1]]()
