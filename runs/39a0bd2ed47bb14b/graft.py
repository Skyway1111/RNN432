"""Paired acute swaps of final messages and weights, after all training interventions."""
from common import *
from study import Draw,describe,ratio
from pack import load,write
from score import ARMS,panels
from probe import compare,probe
from risk import change
import time
import sys

X = np.random.default_rng(1711030).normal(size=(1024,10))
NAMES = ['six','HL','LL','LH','HH','pair','gate','changed']
SWAPS = ['intact','message','weight','next rows','other source','other weight','zero','opposite rows']


def layers(w,q):
    a,r,o = unpack(w)
    v = run(w,X,True)
    unit = np.hypot(a,np.sqrt((v*v).mean((0,1))))
    assert unit.min()>0
    start = run(w,q.x)@r.T
    step = np.stack([q.lo[:,0],q.hi[:,0]],1)
    h = (start[:,:,None]+step[:,None,:,None]*a).clip(min=0)
    end = np.stack([q.lo[:,1],q.hi[:,1]],1)
    z = (h@r.T)[:,:,:,None]+end[:,None,None,:,None]*a
    m = (o[:8].std(0)*a)**2
    return h,z,r,o,unit,m/m.sum()


def swap(one,two,ix,q):
    h,z,r,o,s,m = one
    g,_,v,_,t,_ = two
    j,I,k,B = ix[0],ix[1:4],ix[4],ix[5:]
    def shift(j,I,weights=False):
        source = h[...,j:j+1]*t[j]/s[j] if weights else g[...,j:j+1]
        return source*(v[I,j]*s[I]/t[I])-h[...,j:j+1]*r[I,j]
    initial = z.clip(min=0)@o.T
    def assess(i=None,delta=None):
        if i is not None:
            edited = z[...,i]+delta[...,None,:]
            logits = initial+(edited.clip(min=0)-z[...,i].clip(min=0))@o[:,i].T
            gate = (z[:,:,1,0]<=0)@m
            gate += ((edited[:,:,1,0]<=0).astype(float)-(z[:,:,1,0,i]<=0))@m[i]
        else:
            logits = initial
            gate = (z[:,:,1,0]<=0)@m
        out = logits.reshape(len(z),2,4,10)
        correct = compare(out,q.y)
        left = np.take_along_axis(out[:,:,:3],q.pair[...,None],-1)
        right = np.take_along_axis(out[:,:,:3],q.rival[...,None],-1)
        mean = lambda y:q.p@y.reshape(len(z),-1).mean(1)
        return [mean(correct[:,:,:3].all((1,2))),*[mean(correct[:,:,i]) for i in (2,0,1,3)],
                mean((left>right).all((1,2))),mean(gate),mean(initial.argmax(-1)!=logits.argmax(-1))]
    main = shift(j,I)
    return np.array([assess(),assess(I,main),assess(I,shift(j,I,True)),assess(B,shift(j,B)),
                     assess(I,shift(k,I)),assess(I,shift(k,I,True)),assess(I,-h[...,j:j+1]*r[I,j]),
                     assess(B,main*s[B]/s[I])])


def substitutions(w,ix,q):
    a,b = [layers(v,q) for v in w]
    return np.stack([swap(a,b,ix,q),swap(b,a,ix,q)])


def check():
    d = load(HERE/'calibration.npz')
    ps = panels()
    rng = np.random.default_rng(1711031)
    st = time.process_time()
    for num,(ws,ix) in enumerate(zip(d['w'][:4],d['sites'])):
        w = ws[[ARMS.index(a) for a in 'SR']]
        for q,_ in ps:
            obs = substitutions(w,ix,q)
            assert obs.shape==(2,len(SWAPS),len(NAMES))
            for k,x in enumerate(w):
                ref = probe(x,ix,q)
                np.testing.assert_allclose(obs[k,0], [ref[key] for key in NAMES[:-2]]+[ref['baseOff'],0],atol=1.e-12)
            p = rng.permutation(16)
            xx = np.stack([change(v,2.**rng.uniform(-5,5,16),p) for v in w])
            yp = substitutions(xx,np.argsort(p)[ix],q)
            np.testing.assert_allclose(obs,yp,atol=1.e-11)
    print('Acute substitutions, intact gates and all choices, independent rescalings and common permutation pass',
          'CPU per paired S,R',round((time.process_time()-st)/8,4))


def collect():
    pred = load(HERE/'pred.npz',['sites'])
    d = load(HERE/'active.npz',['w','score','fields'])
    w = d['w'][:,[ARMS.index(a) for a in 'SR']]
    ps = panels()
    z = np.stack([[substitutions(ws,ix,q) for q,_ in ps] for ws,ix in zip(w,pred['sites'])])
    keep = [list(d['fields']).index(key) for key in NAMES[:-2]+['baseOff']]
    np.testing.assert_allclose(z[:,:,:,0,:-1],d['score'][:,:,[ARMS.index(a) for a in 'SR']][...,keep],atol=1.e-11)
    write('graft',dict(results=z),True)


def report():
    pred = load(HERE/'pred.npz',['pairs'])
    z = load(HERE/'graft.npz')['results'].mean(1)
    total = z[:,0,0]-z[:,1,0]
    left = z[:,0,0:1]-z[:,0]
    right = z[:,1]-z[:,1,0:1]
    acute = .5*(left+right)
    print('Acute S↔R graft after paired training. Recipient/donor weights normalized by hypot(a_i,RMS h_i), PCG64 1711030 n=1024.')
    print('Columns',*NAMES,'changed = acute switch vs intact; omit switch column for differences.')
    for label,g in [('high',pred['pairs'][:,0]),('matched',pred['pairs'][:,1]),('all',np.arange(len(z)))]:
        b = Draw(len(g))
        print(label,len(g),'S−R observed',*total[g].mean(0).round(7))
        for i,swapname in enumerate(SWAPS):
            print(label,swapname,'S recips',*z[g,0,i].mean(0).round(7),'R recips',*z[g,1,i].mean(0).round(7))
            if i:
                print('symmetric direct',*acute[g,i,:-1].mean(0).round(7))
                b.rows({swapname+' '+name:acute[g,i,k] for k,name in enumerate(NAMES[:3])})
        b.rows({k+' resto':total[g,j]-acute[g,1,j] for j,k in enumerate(NAMES[:4])})
        b.rows({k+' S alone':left[g,1,j] for j,k in enumerate(NAMES[:4])})
        b.rows({k+' R alone':right[g,1,j] for j,k in enumerate(NAMES[:4])})
        b.mean('acute HL minus LL',acute[g,1,1]-acute[g,1,2])
        b.mean('acute six minus half total',acute[g,1,0]-.5*total[g,0])
        b.fraction('six acute direct/total',acute[g,1,0],total[g,0])
        b.fraction('HL acute direct/total',acute[g,1,1],total[g,1])
        b.mean('acute message six minus pure weight',acute[g,1,0]-acute[g,2,0])
        b.mean('acute message six minus next rows',acute[g,1,0]-acute[g,3,0])
        b.mean('acute message six minus other sender',acute[g,1,0]-acute[g,4,0])
        b.mean('acute six minus same norm other rows',acute[g,1,0]-acute[g,7,0])
        b.mean('acute HL minus same norm other rows',acute[g,1,1]-acute[g,7,1])


if __name__=='__main__':
    dict(check=check,collect=collect,report=report)[sys.argv[1]]()
