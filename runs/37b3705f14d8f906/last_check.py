"""Independent analytic label and Torch readout at both final-slot interventions."""
import sys
import numpy as np
import torch
from scipy.special import ndtr

from base import DEN, ROOT, read, seed
from check import diff, exact


def med(x):
    u = ndtr(x)
    target = []
    for j in range(3):
        a,b,c = np.roll(u,-j,axis=1).T
        target.append(-2*((a-(b<=a))*(a-(c<=a))-1/3-(b*b+c*c)/2+np.maximum(b,c)))
    return np.column_stack(target)


def evaluate(i):
    stats = read("terminal",i)
    maxerr = 0.
    for n,d,power in ((3,4,4/15),(10,16,DEN)):
        x = np.random.default_rng((2116700+i if i>=0 else 2119699-i) if n==3 else seed(i,5)).standard_normal((16384,n))
        y = x.argsort(1)[:,-2]
        if d==16:
            swap = [0,1,2,3,4,5,6,7,9,8]
            T = exact(x[:,swap])[:,swap]
        else:
            T = med(x)
        key = str(n)+"/"
        maxerr = max(maxerr,diff((T*T).sum()/len(x),stats[key+"power"]))
        for j,arm in enumerate(("V","B","W")):
            val,ans = [],[]
            for w in stats[key+"end"][j,:,0]:
                a,r,o = [torch.from_numpy(part.reshape(-1,d)) for part in np.split(w,[d,d+d*d])]
                X = torch.from_numpy(x)
                h = torch.zeros((len(x),d),dtype=torch.double)
                for t in X[:,:-1].T:
                    h = torch.relu(h@r.T+t[:,None]*a)
                z = (torch.relu(h@r.T+X[:,-1:]*a)@o.T).numpy()
                anchor = (torch.relu(h@r.T)@o.T).numpy()
                score = np.sum(T*(z-anchor))/len(z)/power/np.sqrt(n*z.var(1).mean())
                choices = z.argmax(1)
                val.append([score,(choices==y).mean(),T[np.arange(len(x)),choices].mean()/power])
                ans.append(choices)
            maxerr = max(maxerr,diff((np.array(val[0])-val[1])/2,stats[key+arm+"/D"]))
            guess = np.array(ans)
            if j==0:
                actual = guess
            c = actual[0]!=actual[1]
            g = guess[0]!=guess[1]
            hits = (actual==guess).all(0)
            for h in (0,1):
                if h:
                    c &= (actual!=y).all(0)
                    g &= (guess!=y).all(0)
                v = [np.mean(c&hits)*2,c.mean()+g.mean()]
                maxerr = max(maxerr,diff(np.array(v),stats[key+arm+"/count"][:2,h]))
    return maxerr


if __name__=="__main__":
    ids = list(map(int,sys.argv[1:]))
    print("independent terminal readout",len(ids),max(map(evaluate,ids)))
