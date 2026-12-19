"""Paired estimates across independent starts. Scores condition on shared integration panels."""
from itertools import combinations
import sys

import numpy as np
from archive import COUNT,SEEDS,gather,validate
from measure import FIELDS
from predict import NAMES
from spec import ARMS,MASKS,PATHS,R,STEPS,T0,rate,load

PIVOT=np.searchsorted(STEPS,32)
END=np.searchsorted(STEPS,2048)
DRAWS=None
TESTS={}


def signs(a,b):
    return .5+.5*(np.sign(a)*np.sign(b)).mean(-1)


def dot(a,b):
    return (a*b).sum(-1)


def sq(x):
    return dot(x,x)


def cos(a,b):
    norm=np.sqrt(sq(a)*sq(b))
    return np.divide(dot(a,b),norm,out=np.zeros_like(norm),where=norm>0)


def line(name,x,cut=None,kind='>',den=None):
    v=DRAWS@x
    if den is not None:
        v=v/(DRAWS@den)
    assert np.isfinite(v).all(),name
    lo,hi=np.quantile(v[1:],[.025,.975])
    test=''
    if cut is not None:
        ok={'>':lo>cut,'<':hi<cut,'abs<':max(abs(lo),abs(hi))<cut}[kind]
        test=f' {kind}{cut:g} '+('PASS' if ok else 'MISS')
        TESTS[name]=ok
    print(f'{name:40s} {v[0]: .7f} [{lo: .7f},{hi: .7f}]'+test)


def matrix(x):
    return ' '.join(f'{v:.6f}' if np.isfinite(v) else 'NA' for v in x)


def gain(name,model,control,truth,cut=None):
    err=sq(control-truth)
    line(name,err-sq(model-truth),cut,den=err)


def p1(f,p,o):
    print('\nP1. Sign coincidence on all 256 R entries, zero counts half. Primary +32.')
    z=o['w'][...,R].astype(float)
    a=z[:,7]-z[:,0]
    b=z[:,-1]-z[:,-2]
    origin=f['row'][:,0,R].astype(float)
    j=PIVOT
    t=p['tracker'][:,:,j]
    y=a[:,j]
    pred=t[:,0]
    agree=signs(t,y[:,None])
    line('P1 H F',agree[:,0],.65)
    print('rule   sign   cosine   relative MSE vs zero   sign on strongest 16 predicted motions')
    ids=np.argsort(-np.abs(t),axis=2)[:,:,:16]
    yo=np.take_along_axis(y[:,None],ids,axis=2)
    xp=np.take_along_axis(t,ids,axis=2)
    for k,name in enumerate(NAMES):
        print(f'{name:15s}',matrix([agree[:,k].mean(),cos(t[:,k],y).mean(),
            sq(t[:,k]-y).sum()/sq(y).sum(),signs(xp[:,k],yo[:,k]).mean()]))
    for key in ('adam','local','prior','readout','weight','natural','last32','last256',
                'cumulative','rawN','projected','diagonal','directMC','analytic2','frozen'):
        cut=.03 if key in ('adam','local','prior','readout') else .05 if key in (
            'weight','natural','last32','last256','cumulative','rawN') else None
        line('P1 full minus '+key,agree[:,0]-agree[:,NAMES.index(key)],cut)
    gain('P1 full gain over zero',pred,0.,y,.10)
    gain('P1 full gain over direct Adam',pred,t[:,NAMES.index('adam')],y,.10)
    gain('P1 full gain over direct MC',pred,t[:,NAMES.index('directMC')],y)
    other=(pred.sum(0)-pred)/(len(pred)-1)
    line('full minus other-start rule',agree[:,0]-signs(y,other))
    line('full minus actual independent repeat',agree[:,0]-signs(y,b[:,j]))
    line('full mean cosine',cos(pred,y))
    line('repeat mean cosine',cos(b[:,j],y))
    line('full sign of |N|−|T|',signs(pred*np.sign(origin),abs(z[:,7,j])-abs(z[:,0,j])))
    line('full sign at top16 predicted',signs(xp[:,0],yo[:,0]))
    line('full sign on independent +32',signs(pred,b[:,j]))
    print('Time  fullSign   rawSign  localSign  priorSign  readoutSign  fullCos  zeroGain  adamGain  '
          'NmotionSign  repeatSign repeatCos  rmsN−T  forecastRMS')
    for k,step in enumerate(STEPS):
        m=p['tracker'][:,:,k]
        y=a[:,k]
        g=m[:,0]
        same=signs(m,y[:,None]).mean(0)
        vals=[*same[[0,5,1,2,3]],cos(g,y).mean(),1-sq(g-y).sum()/sq(y).sum(),
              1-sq(g-y).sum()/sq(m[:,5]-y).sum(),signs(g,z[:,7,k]-origin).mean(),
              signs(b[:,k],y).mean(),cos(b[:,k],y).mean() if step<=256 else np.nan,np.sqrt(np.mean(y*y)),np.sqrt(np.mean(g*g))]
        print(step,matrix(vals))
    print('Natural movement alone at +32 (no label contrast subtracted)')
    y=z[:,7,j]-origin
    for key in ('full','natural','rawN','velocity','last32','weight','last256','cumulative'):
        line('N motion vs '+key,signs(t[:,NAMES.index(key)],y))
    print('Stability diagnostic: count, mean max eigenvalue, full signs')
    for sel in [p['unstable']>0,p['unstable']==0]:
        if sel.any():
            print(sel.sum(),p['eigen'][sel].mean(),agree[sel,0].mean())
    return agree[:,0]


def p2(p,o,z):
    print('\nP2. N minus N with T gradients on designated shared R edges. Positive = true teaching helps.')
    j=PIVOT
    delta=z[:,7:8]-z[:,8:16]
    d=delta[:,:,:,FIELDS.index('D')]
    for i,key in enumerate(MASKS):
        for k in (0,j):
            cut=0 if i<2 else None
            line(f'P2 {key} D +{STEPS[k]}',d[:,i,k],cut,'<' if k==j and i==0 else '>')
    for k in (0,j):
        for a,b in [(1,0),(7,6),(0,5),(1,2),(1,3),(1,4),(1,5)]:
            line(f'+{STEPS[k]} D {MASKS[a]}−{MASKS[b]}',d[:,a,k]-d[:,b,k])
    for i in [0,1,6,7]:
        print(MASKS[i],'+32 positives of',len(d),np.sum(d[:,i,j]>0),'both expected signs',
              np.sum((d[:,i,0]>0)&(d[:,i,j]*(-1 if i%2==0 else 1)>0)))
    print('Mask time, predicted D, direct D, actual D, rms error, positive rate, R10,H,L,Pair,'
          'sum unscaled/preconditioned gradient edit norms')
    for i,name in enumerate(MASKS):
        for k,step in enumerate(STEPS[:7]):
            pred=p['pred'][:,i,k]
            y=d[:,i,k]
            print(name,step,matrix([pred.mean(),p['immediate'][:,i,k].mean(),y.mean(),
                    np.sqrt(np.mean((pred-y)**2)),(y>0).mean(),*delta[:,i,k,1:5].mean(0),
                    *o['dose'][:,i,k].mean(0)]))
    y=d[:,:6,j]
    pred=p['pred'][:,:6,j]
    line('all six +32 mask sign',signs(pred,y))
    gain('all six +32 D gain vs zero',pred,0.,y)
    gain('all six +32 D gain vs immediate',pred,p['immediate'][:,:6,j],y)
    for k in [j,6]:
        for i in [0,1,6,7]:
            for key in ('R10','H','L','Pair','old2H','normD','CE','acc'):
                line(f'{MASKS[i]} {key} +{STEPS[k]}',delta[:,i,k,FIELDS.index(key)])
    return d


def effects(x):
    # Shape start × path assignment × ... -> start × source × ...
    rows=np.arange(8)
    return np.stack([x[:,(rows&i)>0].mean(1)-x[:,(rows&i)==0].mean(1) for i in (4,2,1)],axis=1)


def order(x):
    return x[:,[0,0,1]]-x[:,[1,2,2]]


def p3(f,p,o,z):
    print('\nP3. Labels by use. B earlier Wi,R; L final Wi,R; O readout.')
    j=PIVOT
    paths=z[:,:8]
    main=effects(paths)
    all_f=p['parts'].sum(1)
    ahead=(p['split']*all_f[:,None,None,:]).sum(-1)
    plain=(p['parts']*(all_f*p['pre'])[:,None,:]).sum(-1)
    amp=np.linalg.norm(p['parts'],axis=2)
    y=main[:,:,j,0]
    model=signs(order(ahead[:,:,j]),order(y))
    baseline=signs(order(plain),order(y))
    line('P3 D main ordering +32',model,.65)
    line('P3 ordering gain vs first-step',model-baseline,.05)
    line('main vs raw gradient norm',model-signs(order(amp),order(y)))
    intrinsic=(p['parts']**2*p['pre'][:,None]).sum(-1)
    line('main vs preconditioned force norm',model-signs(order(intrinsic),order(y)))
    line('main vs all other starts',model-signs(order(y.sum(0)-y),order(y)))
    gain('main D +32 gain over zero',ahead[:,:,j],0.,y)
    line('main predicted B vs L ordering',signs(order(ahead[:,:,j])[:,:1],order(y)[:,:1]))
    for i,name in enumerate('BLO'):
        line(f'{name} actual main D +32',y[:,i])
        line(f'{name} predicted main D +32',ahead[:,i,j])
        line(f'{name} main D sign +32',signs(ahead[:,i:i+1,j],y[:,i:i+1]))
    print('time, predicted main D B L O, actual B L O, pair-order model/instantaneous, rms residual, '
          'observed N−T, sum of higher interactions, response sign on R B L O')
    motion=effects(o['w'][:,:8,:,R].astype(float))
    for k,t in enumerate(STEPS):
        y=main[:,:,k,0]
        pred=ahead[:,:,k]
        gap=paths[:,7,k,0]-paths[:,0,k,0]
        isolated=paths[:,[4,2,1],k,0]-paths[:,0:1,k,0]
        print(t,matrix([*pred.mean(0),*y.mean(0),signs(order(pred),order(y)).mean(),
                        signs(order(plain),order(y)).mean(),np.sqrt(np.mean((pred-y)**2)),
                        gap.mean(),(gap-isolated.sum(1)).mean(),
                        *signs(motion[:,:,k],p['split'][:,:,k,R]).mean(0)]))
    print('time arm',*FIELDS)
    for k in [j,6,7,8]:
        for i,name in enumerate(PATHS):
            print(STEPS[k],name,matrix(paths[:,i,k].mean(0)))
    print('Paired N−T long and main effects on behavior, including other positions.')
    for k in [j,6,7,8]:
        for i,key in enumerate(FIELDS):
            gap=paths[:,7,k,i]-paths[:,0,k,i]
            cut={'R10':.035,'H':.06,'L':.05}.get(key) if k==END else None
            line(f'P3 N−T {key} +{STEPS[k]}',gap,cut,'abs<' if key=='L' else '>')
        if k in (j,END):
            for key in ['D','R10','H','L','Pair','normD','CE','acc','R9','H9']:
                b,l,r=main[:,:,k,FIELDS.index(key)].T
                for name,diff in [('B',b),('L',l),('O',r),('B−L',b-l),('L−O',l-r)]:
                    line(f'main {name} {key} +{STEPS[k]}',diff)
    print('Factorial interaction diagnostics. Zero reference T. Long time.')
    for key in ('D','R10','H','L','CE','acc'):
        t,r,l,lr,b,br,bl,n=paths[:,:,END,FIELDS.index(key)].T
        for name,diff in [('BLO',n-bl-br-lr+b+l+r-t),('BL',bl-b-l+t),('BO',br-b-r+t),
                          ('LO',lr-l-r+t),('B only',b-t),('L only',l-t),('O only',r-t),
                          ('drop B',n-lr),('drop L',n-br),('drop O',n-bl)]:
            line(f'{key} {name}',diff)
    return model,baseline


def starts(f,p,o,score,sign,d,model,base):
    print('\nPer start. IDs of R edges are 16*receiver+sender zero based.')
    print('seed, max eigenvalue, sign, bottom top D +1/+32, model and baseline ordering, '
          'N T R10 H L, bottom16, top16')
    z=score['scores'].mean(3)
    for i,s in enumerate(SEEDS[:len(sign)]):
        print(s,matrix([p['eigen'][i],sign[i],*d[i,:2,0],*d[i,:2,PIVOT],model[i],base[i],
                        *z[i,[7,0],-1,1:4].ravel()]),*(','.join(map(str,np.flatnonzero(v))) for v in p['masks'][i,:2]))
    for rep in range(2):
        z=score['scores'][:,:,:,rep]
        x=effects(z[:,:8,:,0])
        f0=p['parts'].sum(1)
        estimate=(p['split'][:,:,PIVOT]*f0[:,None]).sum(-1)
        print('panel',rep,'mask shifts +1 +32 bottom/top, ordering, N−T D R10 H L')
        print(matrix([*(z[:,7:8,0,0]-z[:,8:10,0,0]).mean(0),
                      *(z[:,7:8,PIVOT,0]-z[:,8:10,PIVOT,0]).mean(0),
                      signs(order(x[:,:,PIVOT]),order(estimate)).mean(),
                      *(z[:,7,-1,:4]-z[:,0,-1,:4]).mean(0)]))


def report(f,p,o,s):
    global DRAWS
    n=len(f['row'])
    rng=np.random.default_rng(973124)
    DRAWS=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)])/n
    print('M16,10 CPU B1024 t0',T0,'LR',rate(T0),'n',n,'paired bootstrap 20000 PCG64 973124')
    print('Mean fork',*FIELDS)
    print(matrix(s['base'].mean((0,1))))
    z=s['scores'].mean(3)
    sign=p1(f,p,o)
    d=p2(p,o,z)
    model,base=p3(f,p,o,z)
    starts(f,p,o,s,sign,d,model,base)
    print('Criteria (pointwise paired 95% limits, no joint coverage). NA where no repeat after 256.')
    for k,v in TESTS.items():
        print('PASS' if v else 'MISS',k)


if __name__=='__main__':
    if 'dev' in sys.argv:
        # Development smoke uses one complete 2048 trajectory and no fresh data.
        rows=[{k:np.stack((v,v)) for k,v in load(stage,972980).items()} for stage in ('fork','pred','out','score')]
        report(*rows)
    else:
        rows=[gather(stage) for stage in ('fork','pred','out','score')]
        validate('score',rows[-1])
        report(*rows)
