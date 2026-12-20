"""Train independent starts, without looking at any continuation outcomes."""
from concurrent.futures import ThreadPoolExecutor
import sys
from study import HERE, elapsed, warm, prefix, save, digest, cost

def run(i):
    a = elapsed()
    z = prefix(i)
    save(HERE/".tmp"/f"prefix{i}.npz",**z)
    return i, digest(z["states"]), (elapsed()-a)[1], z["meter"][:,:,1].sum(0)

if __name__=="__main__":
    warm()
    cost()
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for rec in pool.map(run,range(int(sys.argv[2]),int(sys.argv[3]))):
            print("prefix",*rec,flush=True)
            cost()
