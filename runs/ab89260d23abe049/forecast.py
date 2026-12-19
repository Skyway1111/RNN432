"""Predict the effect of equalizing the orientation carried at a single time."""
from hashlib import sha256
import sys

import numpy as np

from base import Cases, HERE, STARTS, STATES, archive, mat, net, run, step

CALIBRATION = np.random.default_rng(936102).normal(size=(4096,9))
PANELS = (936100, 936101)


def rms(w):
    h = run(w,CALIBRATION[:,:6])
    scales = []
    for y in CALIBRATION[:,6:].T:
        h = step(w, h, y)
        scales.append(np.sqrt((h*h).mean(axis=0)).clip(1e-25))
    return scales


def panels(state):
    return [Cases(s, 4096 if state == 'N64' else 1024) for s in PANELS]


def dot(a, b):
    return np.einsum('...i,...i->...',a,b)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b!=0)


class Cut:
    """Axes: sample, incoming low/high, unit. Prefix-order sign held in d."""
    def __init__(self, w, q, j, h, scale):
        self.w, self.q, self.j = w,q,j
        x = np.stack([q.low[:,j],q.high[:,j]],axis=1)
        states = step(w,h[:,None],x[:,:,None])
        l,r = states[:,:,0], states[:,:,1]
        self.c = (l+r)/2
        self.d = d = (l-r)/2
        assert (d[:,0]*d[:,1]>=0).all()
        small = np.where(w.a<0,d[:,1],d[:,0])
        assert np.max(abs(small[:,None])-abs(d)) < 1.e-11
        # Select by magnitude to stay in range even when a tiny difference rounds to zero.
        self.e = d - np.sign(d)*np.minimum(abs(d[:,0:1]),abs(d[:,1:2]))
        self.scale = scale
        self.radius2 = dot(self.e / scale, self.e / scale)
        self.fraction = np.sqrt(divide(self.radius2, dot(d/scale, d/scale)))
        assert np.max(self.fraction) < 1 + 1e-12
        self.uniform = d * self.fraction[...,None]
        self.tails = q.low[:,j+1:3].T
        self.ends = np.stack([q.low[:,3],q.high[:,3]],1)

    def predict(self):
        # Common path from each c, no continuation of either original order or edit.
        w, q = self.w, self.q
        h = self.c
        masks = []
        for x in self.tails:
            h = step(w,h,x[:,None])
            masks.append(h>0)
        final = mat(h,w.R)[:,:,None] + self.ends[:,None,:,None]*w.a
        gates = (final>0).astype(float)
        v = mat((gates[:,:,1]-gates[:,:,0])*q.read(w)[:,None],w.R.T)
        for mask in reversed(masks):
            v = mat(v*mask,w.R.T)
        g = dot(v,self.d)
        change = dot(v,self.e)
        isotropic = g*self.fraction
        f = dot(gates*mat(self.tangent(masks),w.R)[:,:,None],
                q.read(w)[:,None,None])
        return np.column_stack([change[:,0]-change[:,1],isotropic[:,0]-isotropic[:,1],
                                abs(f).mean(axis=(1,2)),g])

    def tangent(self,masks):
        d = self.d
        for mask in masks:
            d = mat(d,self.w.R)*mask
        return d


def cuts(w,q,scales):
    h = run(w, q.x)
    for j,scale in enumerate(scales):
        yield Cut(w,q,j,h,scale)
        if j < 2:
            h = step(w,h,q.low[:,j,None])


def predict(w,qs):
    scales = rms(w)
    return np.stack([[cut.predict() for cut in cuts(w,q,scales)] for q in qs])


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def source():
    return sha256(b''.join((HERE / f'{n}.py').read_bytes() for n in ('base','forecast'))).hexdigest()


def main(smoke=False):
    arms = archive()
    print('weights-only prefix, midpoint tangent on continuation. SHA256 base+forecast',source())
    for state in (STATES if not smoke else ['N64']):
        qs = panels(state) if not smoke else [Cases(936000,256)]
        seeds = STARTS if not smoke else (813000,)
        forecasts = []
        for s in seeds:
            w = net(arms,state,s)
            y = predict(w,qs)
            assert np.isfinite(y).all()
            forecasts.append(y)
        forecasts = np.stack(forecasts)
        mean = np.stack([np.einsum('bsnk,n->bk',x,q.p)/3 for x,q in
                         zip(forecasts.transpose(1,0,2,3,4),qs)]).mean((0,1))
        print(state, forecasts.shape, digest(forecasts), 'E,U,absF,G0,G1,E/absF',
              *(f'{v:.8f}' for v in mean), f'{mean[0]/mean[2]:.8f}')


if __name__ == '__main__':
    main('--smoke' in sys.argv)
