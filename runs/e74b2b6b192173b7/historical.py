"""Paired direct comparison to both original native C++ builds. Timings only."""
from cases import *
from audit import params,sampled,pin,write_raw,round_up
import sys

class Old(ct.Structure):
    _fields_ = [("p",P*16),("seed",U),("d",I*7)]


def method(file,name,args,restype):
    f = getattr(ct.CDLL(str(TMP/(file+".so"))),name)
    f.argtypes,f.restype = args,restype
    return f


solve = method("crossing","solve",(P,P,I,I,P,P,I),ct.c_double)
layout = method("place","layout",(I,U,I,ct.c_double,ct.c_double,P,P),None)
elapsed = method("clock","elapsed",(P,I,I,P),ct.c_long)
speed = method("direct","speed",(P,P,I,P,I,I),I)
switch = method("switch","switching",(P,I,P,I,P,P,I,P),U)


def run(quick=False):
    core,_ = pin()
    params()
    g = rng(5419691 if quick else 5419692)
    s = g.bit_generator.random_raw(32)
    # Original six familiar bases, paired .002 and .004.
    ws = np.ascontiguousarray(models()[:18].reshape(6,3,432)[:,1:]).reshape(-1,432)
    ptr = [ct.cast(f,P).value if f else None for f in (solve,layout,None,None,speed,None,None)]
    for k in ([0,8] if quick else g.permutation(9)):
        k = int(k)
        cap = LADDER[k]
        mode = 12 if k<2 else 4
        public = rivals.geometry(k)
        grid = np.empty_like(public)
        layout(1<<k,key(k),mode,4.5,.9999966023268753,grid.ctypes.data,None)
        diff = np.abs(public-grid)
        print("grid",k,digest(grid),"different fields",int((diff>0).sum()),"max",diff.max())
        assert diff.max()<1e-5
        normal = Job("rivals",7,public,len(grid),cap)
        gen = Job("generated",8,None,len(grid),cap,seed=key(k))
        n = round_up(2*(cap//2880))
        n64 = round_up(cap//2880)
        fresh = sampled(None,n,"fresh")
        value = ct.c_double()
        clocks = ["published","public","published_first","public_first","prior32","fresh","prior64"]
        if k<4:
            a,b,_ = strata.layout(cap,"switch")
            rule = Job("switch",6,a,b)
            clocks += ["published_switch","public_switch"]
        reps = 2 if quick else 9
        t = np.zeros((len(ws),reps,len(clocks)))
        checks = np.zeros((len(ws),5))
        for i in g.permutation(len(ws)):
            w = ws[i]
            f = w.astype("f")
            z = normal.run(w,s)
            info = np.empty(7,np.int32)
            y = solve(w.ctypes.data,grid.ctypes.data,len(grid),cap,info.ctypes.data,None,-1)
            checks[i,:3] = [abs(y-z[3]),info[0]-z[4],info[1]-z[5]]
            assert abs(y-z[3])<1e-6 and (info[:2]==z[4:6]).all()
            pp = ptr+[w.ctypes.data,f.ctypes.data,grid.ctypes.data,None,None,None,None,None,s.ctypes.data]
            bundle = Old((P*16)(*pp),key(k),(I*7)(k,cap,mode,0,0,0,0))
            if k<4:
                switch(w.ctypes.data,1,a.ctypes.data,b,ct.byref(value),None,0,None)
                checks[i,3] = abs(value.value-rule.run(w,s)[3])
                assert checks[i,3]<1e-6
            for r in range(-1,reps):
                for j in g.permutation(len(clocks)):
                    if j in (0,2,4,6):
                        arm = {0:0,2:2,4:5,6:4}[j]
                        ns = elapsed(ct.byref(bundle),arm,n64 if arm==4 else n,ct.byref(value))
                        if arm==2:
                            checks[i,4] = abs(value.value-y)
                            assert checks[i,4]<1e-12
                    elif j==7:
                        ns = switch(w.ctypes.data,1,a.ctypes.data,b,ct.byref(value),None,0,None)
                    else:
                        task = {1:normal,3:gen,5:fresh}.get(j)
                        if j==8: task=rule
                        ns = task.run(w,s)[0]
                    if r>=0: t[i,r,j]=ns
        med = np.median(np.median(t,axis=1),axis=0)
        print("history",cap,dict(zip(clocks,(med/1e3).round(3).tolist())),"legacy/public",
              (med[[0,2,4]]/med[[1,3,5]]).round(4),"max differences",checks.max(0),flush=True)
        if not quick: write_raw(D/f"history{cap}.npz",t=t,checks=checks,core=core,n=n,n64=n64,names=clocks)


if __name__=="__main__":
    run("--quick" in sys.argv)
