"""Independent weighted least-squares reconstruction and frozen query coefficients."""
import sys
import time
import numpy as np
from behavior import backgrounds, get, optimum, own, panel
from forecast import forecast, quadrature
from paths import CUTS, IDX, ROOT, TMP, budget, sha
from weights import BLOCKS, load, panel as movement


def fit():
    w0 = load("dev",0).astype(float)
    target = movement(w0, load("dev",1)[:,IDX].astype(float))
    u = movement(w0, load("dev","U")[:,IDX].astype(float))
    beta = np.zeros((6,3,2,8))
    shrink = np.zeros((6,3,2))
    for j in range(len(CUTS)):
        for k, sl in enumerate(BLOCKS):
            energy = np.stack([np.sum(z[:,j,0,sl]**2, axis=1) for z in (u,target)])
            rel = np.max(energy/np.median(energy, axis=1, keepdims=True), axis=0)
            wt = np.minimum(1., 1.5/rel)
            features = np.concatenate([w0[:,None,sl], u[:,:j+1,0,sl]], 1)
            X = features.transpose(0,2,1).reshape(-1, j+2)
            y = target[:,j,:2,sl].transpose(0,2,1).reshape(-1, 2)
            w = np.repeat(wt, features.shape[-1])
            w /= w.sum()
            mu = w @ X
            std = np.sqrt(w @ ((X-mu)**2))
            X = np.column_stack([np.ones(len(X)), (X-mu)/std])
            ridge = np.sqrt(.10)*np.eye(X.shape[1])
            ridge[0,0] = 0
            reg = np.vstack([X*np.sqrt(w[:,None]), ridge])
            obs = np.vstack([y*np.sqrt(w[:,None]), np.zeros((X.shape[1],2))])
            q = np.linalg.lstsq(reg, obs, rcond=None)[0]
            beta[j,k,:,1:j+3] = q[1:].T/std
            beta[j,k,:,0] = q[0] - beta[j,k,:,1:j+3] @ mu
            for m in range(2):
                a = u[:,j,m+2,sl].ravel()
                b = target[:,j,m+2,sl].ravel()
                shrink[j,k,m] = (a @ b)/(a @ a)
    law = []
    for j in range(len(CUTS)):
        z = get("dev1","fit")[:,j]
        feat = list(backgrounds(z,"fit")) + list(own(get("devU","fit")[:,j]))
        law.append(optimum(feat, z.argmax(-1)))
    np.savez_compressed(ROOT/"advice.npz", beta=beta, shrink=shrink, law=np.array(law),
                        dev=load("dev",1)[:,IDX,0])
    print("reconstructed from development only. Norm of own law weights by update", np.sum(np.array(law)[:,9:],1))


def verify():
    x = panel("eval")[:256]
    start = time.process_time()
    _ = quadrature()
    print("conditional Sobol grid CPU", time.process_time()-start)
    errors = []
    for i in (0, 1):
        t = time.process_time()
        w0 = load("test",0)[i]
        answer = forecast(w0, x)
        print("standalone +256 queries", i, "CPU", time.process_time()-t, budget())
        target = np.load(TMP/"w-U.npy",mmap_mode="r")[i]
        paired = [answer["weights"]-w0, answer["increment"], answer["m"], answer["v"]]
        e = np.max(abs(np.stack(paired, axis=1)-target))
        assert e < 1.e-10
        np.testing.assert_array_equal(answer["virtual_weights"], load("test","U")[i,IDX,0])
        p = np.load(TMP/"law-U.npy", mmap_mode="r")[i,:,:len(x)]
        np.testing.assert_array_equal(answer["prob"].astype("f4"), p)
        errors.append(e)
    print("Independent regression, max abs W/inc/m/v gap", max(errors))
    print("Both virtual paths bitwise exact and all 30,720 predicted FP32 probabilities identical", budget())


if __name__ == "__main__":
    fit()
    if "fit-only" not in sys.argv:
        verify()
