"""Development-only comparison of causal edits."""
import numpy as np
from account import ERROR,REPLACE
from specific import SITES
from develop import load,mse


def check():
    L,Q = load("score","L dynamic")
    parts, repl, pairs, closure = load("account", "parts repl replPairs closure")
    native = L[:,[0,1],[0,1]]
    print("closure", closure.max())
    for u in range(2):
        a = parts[:,u,u]
        err = a.sum(1)
        print("terms",u,"mse/error",mse(err)/mse(native[:,u]),"max dev",np.max(np.mean(err**2,1))/np.sum(np.mean(err**2,1)))
        for name, ar in zip(ERROR,a.transpose(1,0,2)):
            print(name, "share", round((ar*err).sum()/(err**2).sum(),4),
                  "power",round(mse(ar)/mse(err),4))
        for name,z,c in zip(REPLACE,repl[:,u].transpose(1,0,2),pairs[:,u].sum((0,1))):
            print(name,"/H",round(mse(z-native[:,u])/mse(err),4),"F1",round(2*c[0]/sum(c[1:3]),4))
    try:
        site,pairs = load("sparse","siteL sitePairs")
    except FileNotFoundError:
        return
    direct = L[:,:,1]-L[:,:,0]
    for k,name in enumerate(SITES):
        c = pairs[:,:,:,k,:].sum((0,1,2))
        print(name, "site F1",round(2*c[0]/sum(c[1:3]),4),"rate",round(c[1]/c[2],4),
              "resid",round(mse(site[:,:,k]-L[:,[0,1],[1,0]])/mse(direct),4))


if __name__=="__main__":
    check()
