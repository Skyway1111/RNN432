"""Reciprocal transfer along the readout-to-input derivative, with local optimizer histories."""
from base import *
from study import fork,ARMS
from collect import load_block

MODES="base direct other norm numerator confidence both".split()
ROUTES=[x+"-"+y for x in ("N","Tj") for y in MODES]
DURATION=4096


@cache
def compile_route():
    from az.native import kernel, F64, INT
    build()
    return kernel(__file__,"route",(ct.c_void_p,INT,INT,INT,F64,F64,F64,F64,F64),
                  "-march=native","-ffast-math","-fopenmp-simd")


def route(row, steps=END-CUT, audit=False):
    lib=compile_route()
    j=1-int(row["k"])
    state=fork(row,["N","Tj"])[0].repeat(len(MODES),axis=0)
    initial=state[:,0,8+j]-state[:,0,6+j]
    shadow=np.column_stack([initial,state[::-1,2,8+j]])
    stats=np.zeros((len(state),6))
    rng=suffix_rng(row)
    out=np.empty((CHUNK,len(state),10))
    release=np.zeros((len(state),2),np.int32)
    probes=[]
    trace=[]
    for h in range(0,steps,CHUNK):
        n=min(CHUNK,steps-h)
        data=rng.standard_normal((n,2,BATCH))
        if h<DURATION:
            lib(tiny._kernel(),CUT+h,n,j,data,state,shadow,out,stats)
        else:
            tiny._kernel()(CUT+h,n,len(state),data,state,out,release)
        if audit:
            trace.append(out[:n].copy())
        if not np.isfinite(out[:n]).all():
            raise ArithmeticError(row["seed"])
        if h+n in (512,1536,4096,6656,10752):
            probes.append(state[:,0].copy())
    if not all(np.isfinite(x).all() for x in (state,shadow,stats)):
        raise ArithmeticError(row["seed"])
    if audit:
        return np.concatenate(trace),state,shadow,stats
    return dict(seed=row["seed"],final=state[:,0],probes=np.stack(probes),shadow=shadow,stats=stats)


def collect_route(root,start,stop):
    import time
    compile_route()
    z=dict(np.load(root/"panel.npz"))
    eligible=np.flatnonzero(z["T"])
    assert start%16==stop%16==0 and stop<=len(eligible)
    for left in range(start,stop,16):
        path=root/f"route-{left:04}.npz"
        if path.exists():
            raise FileExistsError(path)
        tic=time.process_time()
        indices=eligible[left:left+16]
        result=stack(list(paired(lambda i:route(parts(z,i)),indices)))
        blocks={i:load_block(root,"main",i) for i in set(indices//16*16)}
        raw=np.stack([blocks[i//16*16]["final"][i%16,[0,ARMS.index("Tj")],0] for i in indices])
        np.testing.assert_array_equal(result["final"][:,::len(MODES)],raw)
        np.savez(path,**result)
        print(path.name,digest(*result.values()),"cpu",round(time.process_time()-tic,3),flush=True)


if __name__=="__main__":
    import sys
    collect_route(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
