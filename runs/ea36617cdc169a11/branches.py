"""Paired interventions at actual and symmetrized prefix states."""
import sys
import numpy as np

from az import overlap as o
from train import train, TMP
from edits import forks
from predict import forecast
from records import DEV, save, load

HORIZONS = np.array([128,512,1024,2048,4096,8192,16384,32768])
SIZES = {"real":144, "sym":112}


def source(family, age):
    if DEV:
        d = np.load(TMP/"n48.npz")
        n = int(sys.argv[-1]) if sys.argv[-1].isdigit() else len(d["seeds"])
        seed, sequence = d["seeds"][:n], d["states"][:n,list(d["ages"]).index(age)]
    else:
        d = load("prefix" if age<=8192 else "ordinary")
        n = SIZES[family]
        j = list(d["cuts" if age<=8192 else "stops"]).index(age)
        seed, sequence = d["seed"][:n], d["state"][:n,j]
    m = np.array([o.eligible(w) for w in sequence[:,0]])
    return seed[m], sequence[m]


def freeze(family, age):
    seed, root = source(family,age)
    name, states, cfg = forks(root,age,family)
    horizons = HORIZONS if age>=8192 else HORIZONS[:-1]
    arms = len(name)
    # For local norm controls only, approximate the realized rate multiplier by one.
    policy = cfg.copy()
    policy[policy[:,3]==1,:3] = 9
    policy[:,3] = 0
    p, enrolled, good = forecast(states.reshape(-1,3,10), age, age+horizons,
                                 np.tile(policy,(len(seed),1)), switch=age,
                                 scheme="bridge" if age<4096 else "law", block=128)
    save(family+str(age)+"p", seed=seed, names=name, cfg=cfg, init=states, horizons=horizons,
         forecast=p.reshape(len(seed),arms,len(horizons),10), ok=good.reshape(len(seed),arms),
         valid=enrolled.reshape(len(seed),arms))


def run(family, age):
    key = family+str(age)
    d = load(key+"p")
    seeds = d["seed"]
    stream = 10*age + int(family=="sym")
    path, info = train(seeds, d["init"], age, age+d["horizons"], d["cfg"], stream)
    save(key, seed=seeds, w=path[:,:,:,0], info=info)


if __name__ == "__main__":
    for arg in sys.argv[2].split(","):
        family = "sym" if arg.startswith("sym") else "real"
        age = int(arg.removeprefix(family))
        if sys.argv[1] in ("freeze","pilot"):
            freeze(family,age)
        if sys.argv[1] in ("run","pilot"):
            run(family,age)
