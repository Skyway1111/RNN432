"""Single-cut counterfactuals. No cross-branch state after the fork."""
from base import *

ARMS = ("N M C O R B Fresh Odir Olen Oj Ok "
        "Tj Tk TJ TK Ta Tb Mj Mk Dj Dk Lj Lk Sj Sk Ej Ek "
        "Pj Pk Pdj Pmj GN Gj Gk Qj Qk Xj Xk j64 k64 j512 k512").split()
ALT = "N C O R Tj Tk TJ TK Dj Dk Qj Xj".split()
CORE = "N Tj Tk".split()
PROBES = np.array([1537,1552,1600,1792,2048,3072,4096,8192,12288,14336,16384])
TRACE = "N C O R Tj Tk TJ TK Dj Dk Lj Lk Qj Qk Xj Xk".split()
STOCK,DIR,LEN,GLOBAL,CLOCK,EPS,SILENT,ACTIVE,P64,P512 = range(10)


def fork(row, names):
    a,k = int(row["arm"]),int(row["k"])
    j = 1-k
    jix,kix = np.array([6+j,8+j]),np.array([6+k,8+k])
    w,m,v = row["duo"][a]
    post = row["tail"][a]
    donor = row["duo"][1-a]
    if not np.all((0<=post)&(post<=v)):
        raise ValueError("invalid history")
    state = np.tile(row["duo"][a],(len(names),1,1))
    mode = np.zeros(len(names),np.int32)
    gap = np.zeros((len(names),10))
    q = np.tile(row["q"],(len(names),1))
    for u,name in enumerate(names):
        _,mu,vu = state[u]
        if name in ("M","C","O","R","B","Fresh","Odir","Olen","Oj","Ok"):
            mu[:] = 0
            if name!="M":
                vu[:2] = 0
            if name in ("R","B","Fresh"):
                vu[2:6] = 0
            if name in ("O","B","Fresh","Odir","Olen"):
                vu[6:] = 0
            if name in ("Oj","Ok"):
                vu[jix if name=="Oj" else kix] = 0
            if name in ("Odir","Olen"):
                gap[u,6:] = v[6:]
                mode[u] = DIR if name=="Odir" else LEN
            if name=="Fresh":
                mode[u] = CLOCK
        elif name in ("N","GN"):
            mode[u] = GLOBAL if name=="GN" else STOCK
        elif name in ("TJ","TK","Ta","Tb"):
            h = {"TJ":2+3*j,"TK":2+3*k,"Ta":j,"Tb":k}[name]
            vu[h] = post[h]
        else:
            site = jix if "j" in name else kix
            if name in ("Mj","Mk"):
                mu[site] = 0
            elif name=="Pmj":
                mu[site] = donor[1,site]
            elif name in ("Pj","Pk","Pdj"):
                other = donor[2,site]
                if name!="Pdj":
                    vu[site] = other
                else:
                    # Keep the smaller v in the stored track. Reconstruct the larger by addition.
                    vu[site] = np.minimum(other,v[site])
                    gap[u,site] = abs(other-v[site])
                    mode[u] = LEN if other[0]>v[site[0]] else DIR
            elif name in ("Sj","Sk"):
                vu[site] /= 64
            else:
                vu[site] = post[site]
                gap[u,site] = v[site]-post[site]
                if name[0] in "jk":
                    mode[u] = P64 if name[1:]=="64" else P512
                else:
                    mode[u] = dict(T=STOCK,D=DIR,L=LEN,E=EPS,G=GLOBAL,
                                   Q=SILENT,X=ACTIVE)[name[0]]
    return state,mode,gap,q


def run(row, names=ARMS, alternate=False, stop=END, audit=False):
    lib = build()
    state,mode,gap,q = fork(row,names)
    rng = suffix_rng(row,alternate)
    out = np.empty((CHUNK,len(names),10))
    stats = np.zeros((len(names),6))
    probes = []
    trace = []
    for t in range(CUT,stop,CHUNK):
        n = min(CHUNK,stop-t)
        data = rng.standard_normal((n,2,BATCH))
        ret = lib.advance(tiny._kernel(),t,n,len(names),mode,gap,data,state,q,out,stats)
        if ret or not np.isfinite(out[:n]).all():
            raise ArithmeticError((row["seed"],t,ret))
        if audit:
            trace.append(out[:n].copy())
        probes.extend(out[PROBES[(PROBES>t)&(PROBES<=t+n)]-t-1])
    if not (np.isfinite(state).all() and np.isfinite(stats).all() and np.isfinite(q).all()):
        raise ArithmeticError("nonfinite endpoint")
    if audit:
        return np.concatenate(trace),state,q,stats
    path = np.stack(probes)
    np.testing.assert_array_equal(path[-1],state[:,0])
    return dict(seed=row["seed"],final=state,probes=path[:-1],stats=stats,
                last=json.dumps(rng.bit_generator.state))
