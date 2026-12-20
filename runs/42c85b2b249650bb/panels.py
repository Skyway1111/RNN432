"""Evaluation on fresh Gaussian queries, independent of update batches."""
import numpy as np
from paths import BASE

EYE = np.eye(10)
DETECT = 1024


def panels(mode):
    if mode == "test":
        return np.concatenate([np.random.default_rng(BASE+k).standard_normal((2048,10)) for k in (6002,6003)])
    return np.random.default_rng(BASE+(6000 if mode=="pilot" else 6001)).standard_normal((2048,10))


def forward(w, x, role=False):
    a = w[:16].astype(float)
    r = w[16:272].astype(float).reshape(16,16)
    o = w[272:].astype(float).reshape(10,16)
    h = np.zeros((len(x),16))
    if role:
        err = np.zeros(16)
        scale = np.where(a>0,a,1.)
        inc = np.diff(np.maximum.accumulate(x[:DETECT].clip(0),axis=1),axis=1,prepend=0)
    for t in range(10):
        h = np.maximum(0,h@r.T+x[:,t:t+1]*a)
        if role:
            err += ((h[:DETECT]/scale-inc[:,t:t+1])**2).sum(0)
    z = h@o.T
    if not role:
        return z
    d = int(np.where(a>0,err,np.inf).argmin()) if np.any(a>0) else -1
    return z,d


def observe(ws,x):
    z = np.empty((*ws.shape[:-1],len(x),10),np.float32)
    role = np.empty(ws.shape[:-1],np.int8)
    for idx in np.ndindex(role.shape):
        z[idx],role[idx] = forward(ws[idx],x,True)
    return z,role
