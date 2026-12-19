"""Development-only decomposition on e74303c, before choosing main localized interventions."""
import sys
import time
from base import *

ARMS = "N C O R B Oj Ok J K tailj tailk tailJ tailK tailA tailB donor donorK j64 K64".split()


def states(row):
    k,arm = row["k"],row["arm"]
    j = 1-k
    I = np.array([6+j,8+j])
    L = np.array([6+k,8+k])
    J,K = 2+3*j,2+3*k
    z = np.repeat(row["duo"][arm][None],len(ARMS),axis=0)
    z[1:9,1] = 0
    z[1:9,2,:2] = 0
    z[2,2,6:] = 0
    z[3,2,2:6] = 0
    z[4,2] = 0
    for a,ix in enumerate((I,L,J,K)):
        z[5+a,2,ix] = 0
    for a,ix in enumerate((I,L,J,K,j,k)):
        z[9+a,2,ix] = row["tail"][arm,ix]
    z[15,2,I] = row["duo"][1-arm,2,I]
    z[16,2,K] = row["duo"][1-arm,2,K]
    z[17,2,I] *= 64
    z[18,2,K] *= 64
    return z


def run(row,recent=False):
    train = tiny._kernel()
    state = states(row)
    if recent:
        j,k=1-row["k"],row["k"]
        state=state[[0,9,10,15,0,0,0,0,0,0]]
        for b,h in enumerate((j,k)):
            ids=[6+h,8+h]
            state[4+b,2,ids] /= 64
            state[6+b,2,ids] /= 4096
            state[8+b,1,ids] = 0
    out = np.empty((CHUNK,len(state),10))
    release = np.zeros((len(state),2),np.int32)
    rng = suffix_rng(row)
    probe = []
    for t in range(CUT,END,CHUNK):
        train(t,CHUNK,len(state),rng.standard_normal((CHUNK,2,BATCH)),state,out,release)
        if t==CUT:
            probe.extend(out[[0,15,63,255]].copy())
        if t+CHUNK in (2048,3072,4096,8192,12288,16384):
            probe.append(state[:,0].copy())
    return dict(**row,path=np.stack(probe),final=state)


def report(z):
    n = len(z['seed'])
    w = z["path"]
    k,p = z["k"],z["p"]
    j = 1-k
    i = np.arange(n)
    D = (w[i,:,:,8+j]-w[i,:,:,6+j])*p[:,None,None]
    E = (w[i,:,:,8+k]-w[i,:,:,6+k])*p[:,None,None]
    A = w[i,:,:,j]*p[:,None,None]
    h = sides(w[:,-1])==p[:,None]
    print('dev N=',n,'D',z["arm"].sum(),'arm hit at 16384, switches from N, average signed weak d at t1537,1552,1600,1792,2048,3072 then mean A2048, E2048 on D that start one-sided')
    mask = (sides(z['duo'][i,z['arm'],0])==p)&(z['arm']==1)
    for a,name in enumerate(ARMS):
        print('%7s'%name,h[:,a].sum(),(h[:,a]!=h[:,0]).sum(), np.round(D[mask,:6,a].mean(0),4),
              np.round([A[mask,4,a].mean(),E[mask,4,a].mean()],3))
    print('diff O-C,O-R,Oj-Ok,tailj-N,tailj-j64',[(int((h[:,a]&~h[:,b]).sum()),int((~h[:,a]&h[:,b]).sum())) for a,b in ((2,1),(2,3),(5,6),(9,0),(9,17))])


def devmeta(n,donor=False):
    ROOT.mkdir(exist_ok=True)
    archive=ROOT/"sensitive.npz"
    if not archive.exists():
        content=subprocess.check_output(["git","show","e74303c:runs/6fce86ad21e64a90/evidence.npz"])
        archive.write_bytes(content)
    z = dict(np.load(archive))
    i = np.flatnonzero((z['weak'][:,0]==0)!=(z['weak'][:,1]==0))[:n]
    build()
    rows = list(paired(lambda b:prefix(z["seed"][b],z["w"][b],z["weak"][b],donor),i))
    np.testing.assert_array_equal(stack(rows)["duo"],z["cut"][i])
    return rows,z["final"][i, np.array([r["arm"] for r in rows]),0]


if __name__ == "__main__":
    n = int(sys.argv[1])
    for recent in (False,True):
        tic = time.process_time()
        rows,actual = devmeta(n,donor=not recent)
        result = stack(list(paired(lambda row:run(row,recent),rows)))
        np.testing.assert_array_equal(result["final"][:,0,0],actual)
        print("exact native, elapsed CPU",time.process_time()-tic)
        if recent:
            print("actual recent terms. N Tj Tk altj 1/64j 1/64k 1/4096j 1/4096k mj mk")
            print((sides(result["path"])==result["p"][:,None,None]).sum(0))
        else:
            print("pilot donor with reset v and autonomous last 64 steps")
            report(result)
