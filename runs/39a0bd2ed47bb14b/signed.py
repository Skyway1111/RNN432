"""Which polarity transmits actual high-token information at the last step?"""
from graft import layers
from probe import Panel,compare,probe
from common import *
from pack import load,write
from score import ARMS,AFTER
from study import Draw
import sys,time

P = Panel(1024,1711060)
TAGS = ['N32','S32','R32','C32','S64','R64']
EDITS = ['full','neg','pos','neg10','pos10','negOther','posOther']
KEYS = ['HL loss','HH loss','six loss','HL flip','HH flip','HL recover','HH recover']


def one(w,ix,q):
    h,z,r,o,s,_ = layers(w,q)
    j,I,B = ix[0],ix[1:4],ix[5:8]
    logits = (z.clip(min=0)@o.T).reshape(len(z),2,4,10)
    truth = compare(logits,q.y)
    base = logits[:,:,2:]
    key = q.y[:,:,2:]
    eligible = truth[:,:,:2].all((1,2))
    ok = truth[:,:,2:]
    state = z[:,:,1]
    d = h[:,:,1,j]-h[:,:,0,j]
    coef = r[I,j]
    intact = -d[:,:,None]*coef
    moved = -d.clip(min=0)[:,:,None]
    target = [moved*coef.clip(max=0),moved*coef.clip(min=0)]
    def score(J,delta):
        src = state[...,J]
        out = base+((src+delta[:,:,None]).clip(min=0)-src.clip(min=0))@o[:,J].T
        v = compare(out,key)
        mean = lambda y:q.p@y.mean(1)
        loss = mean(ok.astype(float)-v)
        six = q.p@(eligible*(ok[:,:,0].all(1).astype(float)-v[:,:,0].all(1)))
        return [*loss,six,*mean(out.argmax(-1)!=base.argmax(-1)),*mean(v&~ok)]
    rows = [score(I,intact),*[score(I,z) for z in target],*[score(I,z*.1) for z in target],
            *[score(B,z*s[B]/s[I]) for z in target]]
    return np.array(rows)


def check():
    from risk import change
    rng = np.random.default_rng(1711061)
    c = load(HERE/'calibration.npz')
    t = time.process_time()
    for w,ix in zip(c['state'][:10,0],c['sites']):
        obs = one(w,ix,P)
        ref = probe(w,ix,P)
        np.testing.assert_allclose(obs[0,:2],[ref['HLloss'],ref['HHloss']],atol=1.e-12)
        p = rng.permutation(16)
        x = change(w,2.**rng.uniform(-4,4,16),p)
        np.testing.assert_allclose(one(x,np.argsort(p)[ix],P),obs,atol=1.e-12)
    print('Signed donor control recovery and gauge checks pass. CPU 20 evaluations',time.process_time()-t)


def inputs():
    a = load(HERE/'active.npz',['w'])['w']
    b = load(HERE/'release.npz',['w'])['w']
    w = np.stack([a[:,ARMS.index(k)] if t=='32' else b[:,AFTER.index(k)] for k,t in ((s[0],s[1:]) for s in TAGS)],1)
    return w,load(HERE/'pred.npz',['sites'])['sites']


def collect():
    w,ids = inputs()
    z = np.array([[one(x,ix,P) for x in row] for row,ix in zip(w,ids)])
    assert z.shape==(len(w),len(TAGS),len(EDITS),len(KEYS)) and np.isfinite(z).all()
    write('signed',dict(data=z),True)


def report():
    z = load(HERE/'signed.npz')['data']
    ids = load(HERE/'pred.npz',['pairs'])['pairs'][:,0]
    print('Last-step signed donor changes PCG64 1711060 n1024. Positive loss = fewer correct choices.')
    print('Columns',*KEYS)
    for stratum,group in [('high',ids),('all',np.arange(len(z)))]:
        print(stratum,len(group))
        b = Draw(len(group))
        for k,name in enumerate(TAGS):
            x = z[group,k]
            for a,row in zip(EDITS,x.mean(0)):
                print(name,a,*row.round(6))
            pref,alt = (2,1) if name[0]=='R' else (1,2)
            b.rows({name+' preferred '+KEYS[i]:x[:,pref,i] for i in range(3)})
            for i in (0,2):
                b.mean(name+' preferred−alternate '+KEYS[i],x[:,pref,i]-x[:,alt,i])
                b.mean(name+' preferred−next rows '+KEYS[i],x[:,pref,i]-x[:,pref+4,i])
                b.mean(name+' weak preferred−other sign '+KEYS[i],x[:,pref+2,i]-x[:,alt+2,i])


if __name__=='__main__':
    dict(check=check,collect=collect,report=report)[sys.argv[1]]()
