"""Archive only. Fast mechanical and first-stage checks."""
from pathlib import Path
import sys
import numpy as np
from phase import (K, ANGLE, WAVE, Geometry, F, angle_matrix, delta, forward, idx, length,
                   matched, paired, permute_matrix, run_net, score_changes, shift, signed, target_shift)

ROOT = Path(__file__).resolve().parents[3]


def zoo(s, t):
    src = ROOT / "data"
    which = "checkpoints" if t else "models"
    with np.load(src / (which + ".npz")) as z:
        prefix = (f"s{s}.{t*1024}" if t else s) + "."
        return tuple(z[prefix + a] for a in ("Wi", "Wh", "Wo"))


def pilot(w, x, b, rng, ridge):
    a, R, O = w
    geo = Geometry(w, b, ridge)
    U = geo.U
    h = forward(w, x[:, :K])
    q = geo.read(h)
    y = np.argsort(x,axis=1)[:,-2]
    c = run_net(w, x)
    acts = lambda z: idx(forward(w, x[:, K:], geo.write(z)) @ O.T)
    np.testing.assert_allclose(geo.write(q), h, atol=1e-9)
    np.testing.assert_array_equal(acts(q), c)
    diag, miss, sham = [], [], []
    for k in WAVE:
        A = angle_matrix((WAVE==k) * np.pi / 2)
        plus, minus, s, t = paired(q, U, A, rng)
        for v in [plus,minus,s,t]:
            np.testing.assert_allclose(length(q+v), length(q), atol=1e-9)
            np.testing.assert_allclose(length(v), length(plus), atol=1e-9)
        score = signed(c, acts(q+plus), acts(q+minus))
        diag.append(score[c<K].mean(axis=0))
        miss.append(score[(c<K)&(c!=y)].mean(axis=0))
        sham.append(signed(c, acts(q+s), acts(q+t))[c<K].mean(axis=0))
    m = np.array(diag)
    off = abs(m[~np.eye(3,dtype=bool)]).mean()
    perf = []
    for d in (1,-1):
        p = target_shift(d)
        A = permute_matrix(p)
        np.testing.assert_allclose(A, angle_matrix(d * ANGLE), atol=1e-12)
        xp = shift(x, p)
        yp = np.argsort(xp, axis=1)[:, -2]
        star = run_net(w, xp)
        dx = delta(q, U, A)
        pred = acts(q+dx)
        opp = acts(q+delta(q, U, A.T))
        predclip=idx(forward(w,x[:,K:],geo.write(q+dx).clip(min=0)) @ O.T)
        singles = [acts(q+delta(q,U,angle_matrix(d*ANGLE*(WAVE==k)))) for k in WAVE]
        row=score_changes(c,star,pred,yp)+score_changes(c,star,opp,yp)[1:]+[
            score_changes(c,star,predclip,yp)[1],
            max(score_changes(c,star,z,yp)[1] for z in singles),
            (geo.write(q+dx)<-1e-10).any(axis=1).mean()]
        perf.append(row)
    return np.r_[(c==y).mean(),np.diag(m),off,np.diag(miss).mean(),np.diag(sham).mean(),
                 np.mean(perf,axis=0),geo.power/geo.power.sum(),geo.cond]


if __name__=='__main__':
    np.set_printoptions(precision=3, linewidth=215, suppress=True)
    rng=np.random.default_rng(1879002)
    if len(sys.argv)>1 and sys.argv[1]=='smoke':
        x=rng.normal(size=(512,10))
        b=rng.normal(size=(4096,10))
        print(pilot(zoo(0,16384),x,b,rng,1e-6))
    else:
        x=rng.normal(size=(4096,10))
        b=rng.normal(size=(32768,10))
        print('acc diag1:3 off wrong sham | agree recall wrong opp oppWrong clipped best1 anyneg | power1:3 cond')
        for t in [1024,4096,16384,65536,2**20]:
            for s in range(5):
                print(t,s,pilot(zoo(s,t),x,b,rng,1e-6))
        print('example',pilot(zoo('example',0),x,b,rng,1e-6))
