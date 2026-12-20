"""Registered tests and simultaneous uncertainty. Positive direction is favorable."""
import numpy as np
from paths import BASE


def bootstrap(n):
    return np.random.default_rng(BASE+9000).multinomial(n,np.full(n,1/n),20000).astype(float)


def primary(m,draws):
    d = np.vstack([np.ones(draws.shape[1]),draws])
    tests = []

    def include(name,obs,threshold=0.,direction=1):
        tests.append((name,obs,threshold,direction))

    def mean(a):
        return d@a/d.sum(1)

    def ratio(a,b):
        return (d@a)/(d@b)

    include("P1 K/E raw W SSE 1024",ratio(m["rawWK"][:,0],m["rawWE"][:,0]),1.,-1)
    for k in "EP":
        include("P1 K-"+k+" path match 4096",mean(m["rawK"][:,2,0]-m["raw"+k][:,2,0]))
    skill = m["IE"][:,-1]
    include("P2 E I 32768",mean(skill),.001)
    for k in "UC":
        include("P2 E-"+k+" I 32768",mean(skill-m["I"+k][:,-1]))
    same = m["roleA"][:,2]==m["roleB"][:,2]
    success = m["role1"][:,-1]==m["role2"][:,-1]
    include("P3 detector agreement lift",ratio(success&same,same)-ratio(success&~same,~same),.10)
    include("P3 choice agreement cov",mean(m["same4096"][:,-1]))
    include("P4 E/U W SSE 32768",ratio(m["WEM"][:,-1],m["WUM"][:,-1]),1.,-1)
    include("P4 clipped I - .25 S",mean(m["clipEI"][:,-1]-.25*m["clipS"][:,-1]))
    return tests


def inference(m,draws):
    tests = primary(m,draws)
    vals = np.column_stack([x[1] for x in tests])
    estimate,sim = vals[0],vals[1:]
    sd = np.std(sim,axis=0,ddof=1)
    assert np.isfinite(vals).all() and (sd>0).all()
    critical = np.quantile(np.abs((sim-estimate)/sd).max(1),.95)
    print("Primary. 20,000 paired start bootstraps conditional on advice, grids and panels.")
    print("Pointwise percentile and simultaneous max-standardized two-sided 95%% bands. Critical %.7f"%critical)
    print("contrast | estimate | pointwise | simultaneous | goal | decision")
    for j,(name,v,cut,sign) in enumerate(tests):
        z,w = v[0],critical*sd[j]
        lo,hi = np.quantile(v[1:],[.025,.975])
        delta = sign*(z-cut)
        verdict = "met" if delta>w else "refuted" if delta < -w else "unresolved"
        print(f"{name:30} {z: .8f} [{lo:.8f},{hi:.8f}] [{z-w:.8f},{z+w:.8f}] "
              f"{'>' if sign==1 else '<'}{cut:.4f} {verdict}")
    return estimate
