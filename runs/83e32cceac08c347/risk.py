"""Predict which old slots the learner will confuse, from intermediate weights."""
from forecast import *
from leaders import *

PAIR = ('M8','Q','O','X8','runner8','R','now')
METHOD = ('mean','teacher','peak','S','O','Q','M8','M','now','winner','geometry','all')
TASKS = ('wrong','old','six','promotion','margin')


def centered(x):
    return x-x.mean(-1,keepdims=True)


def geometry(v,cal,trial,q):
    x,c,mc,mc8,sc8 = cal
    a,r,o = weights(v.astype(float))
    h = prefix(x,a,r)
    z = suffix(h,x,a,r,o)[1]
    sd,_ = scales(h)
    s,_ = scales(z)
    gram = []
    for m in (mc8@h/safe(sd),q,o*s,c@h/safe(sd),sc8@h/safe(sd)):
        p = unit(center(m[:8]))
        gram.append(np.sum(p[SITES[:,0]]*p[SITES[:,1]],1))
    raw = np.deg2rad(eigen(r)[-2])
    gram.append(np.cos(raw*DELAYS))
    lead = leader(v,trial)
    return np.stack(gram),lead


def prepare_risk(dev,start,stop):
    cal = stimulus(1899971 if dev else CALIBRATION)
    challenge0 = challenge(1899969 if dev else 1894005,n=32)
    st = process_time()
    for at in range(start,stop,BLOCK):
        w = arrays(dev,at,'A1')['w'][:,:,-1]
        q = arrays(dev,at,'land')['q']
        items = [geometry(v,cal,challenge0,u) for v,u in zip(w.reshape(-1,432),q.reshape(-1,10,16))]
        geom,lead = [np.stack(a).reshape(*w.shape[:2],*a[0].shape) for a in zip(*items)]
        write(path(dev,at,'geometry'),gram=geom,lead=lead)
        print('through',at+8,'CPU s',process_time()-st)


def roles(score):
    # Selectivity across the 28 slot pairs, removing any global change in quality.
    return {k:centered(score[:,:,j]) for k,j in zip(TASKS[1:],(4,0,5,8))}


def truth(dev,n):
    late = concat(dev,n,'scoreA2',['freq'])
    lead = concat(dev,n,'leaders')['score']
    return dict(wrong=late['freq'][:,:,-1],**roles(lead))


def predictors(dev,n,forecast):
    g = concat(dev,n,'geometry')
    a = concat(dev,n,'land',['b'])
    cur = concat(dev,n,'scoreA1',['freq'])
    now = dict(wrong=cur['freq'][:,:,-1],**roles(g['lead']))
    common = {k:a['b'][:,:,LAG.index(k)] for k in ('S','O','Q','M8','M')}
    common['winner'] = forecast['winner'][:,:,2]
    common['peak'] = np.eye(5)[common['O'].argmax(-1)]
    for task,y in now.items():
        x = {k:(v if task=='wrong' else v@BASIS)[...,None] for k,v in common.items()}
        x['now'] = y[...,None]
        if task=='wrong':
            x['geometry'] = np.concatenate([x[k] for k in ('M8','O','Q')],-1)
        else:
            x['geometry'] = centered(g['gram'][...,:3,:]).swapaxes(-1,-2)
        x['all'] = np.concatenate([x['winner'],x['geometry'],x['now']],-1)
        yield task,x


def fit_risk():
    dst = {}
    target = truth(True,DEVN)
    for task,x in predictors(True,DEVN,freeze(True,DEVN)):
        y = target[task]
        b = y.mean((0,1))
        dst[task+'_mean'] = b
        arm = y.mean(0)
        for u in FULL[1:]:
            idx = [i for i,k in enumerate(KEYS) if k[0]==u]
            if len(idx)==4:
                for i,j in (idx[:2],idx[2:]):
                    arm[[i,j]] = arm[[i,j]].mean(0)
        dst[task+'_teacher'] = arm
        for k,mat in x.items():
            mu = mat.mean((0,1))
            z = (mat-mu).reshape(-1,mat.shape[-1])
            coef = np.linalg.lstsq(z,(y-b).reshape(-1),rcond=None)[0]
            dst[task+'_'+k] = np.vstack((mu,coef))
    np.savez_compressed(HERE/'risk.npz',**dst)
    print('risk parameters',sha(dst))


def forecast_risk(dev,n,pred):
    out = {}
    with np.load(HERE/'risk.npz') as ref:
        for task,x in predictors(dev,n,pred):
            b = ref[task+'_mean']
            arm = ref[task+'_teacher']
            rows = []
            for k in METHOD:
                if k=='mean':
                    rows.append(np.broadcast_to(b,x['now'].shape[:-1]))
                elif k=='teacher':
                    rows.append(np.broadcast_to(arm,x['now'].shape[:-1]))
                else:
                    p = ref[task+'_'+k]
                    rows.append(b+(x[k]-p[:-1])@p[-1])
            out[task] = np.stack(rows,2)
    return out


def assess(dev,n):
    dst = truth(dev,n)
    pred = forecast_risk(dev,n,freeze(dev,n))
    for k,y in dst.items():
        z = pred[k]
        err = np.square(y[:,:,None]-z).mean((0,1,3))
        a,b = y[:,1:3]-y[:,3:5],z[:,1:3]-z[:,3:5]
        e = np.square(a[:,:,None]-b).mean((0,1,3))
        print(k,'methods',METHOD)
        print('population',np.round(err/err[0],4),'paired E',np.round(e/e[0],4))


if __name__=='__main__':
    if sys.argv[1]=='fit':
        fit_risk()
        assess(True,DEVN)
    elif sys.argv[1]=='freeze':
        with np.load(WORK/'frozen.npz') as p:
            write(WORK/'risk.npz',**forecast_risk(False,N,p))
    else:
        _,mode,i,j = sys.argv
        assert mode in ('dev','held')
        prepare_risk(mode=='dev',int(i),int(j))
