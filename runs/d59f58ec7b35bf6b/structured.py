"""Which use of the state changed? Readout, paired slopes and one extra coefficient."""
import sys

import numpy as np

from acquire import SCALARS, SCALAR_AGES, SPLITS, TILTS, initialize_scalar, task
from cube import CACHE, PREF, SIGNS, TAIL, X, Y, contrast, logits, prefix, unpack
from engine import coords, expand, with_channel
from geometry import channel_logits, decode, direction, paired, strict
from summary import RAW, cos, diff, mask, metrics, report, table, verdict


def center_of(key, m):
    return -m if key=='anti' else np.zeros_like(m) if key=='uncentered' else m


def signed_mass(x, shift):
    return x[:, 1:3]-shift[:, None]*x[:, 3:5]


def paired_scores(root, seeds):
    data = dict(np.load(root/'scalar.npz'))
    base, m = paired(seeds)
    dd = np.sign(base[:, 1]-base[:, 2])
    rows = {}
    RAW['scalarSeeds'] = seeds
    for arm in SCALARS:
        shift = center_of(arm,m)
        teacher = 'Q' if arm in ('pulseQ','opposite') else 'P'
        for t in SCALAR_AGES:
            x = data[arm+str(t)]
            y = coords(x,shift)
            net = expand(y)
            r = metrics(net,teacher)
            a = signed_mass(x,shift)
            k = prefix(net)[1]
            carry = np.sum(k*y[:,None,2:6],axis=-1)
            order = (a[:,0]-a[:,1])*dd>0
            slopes = (x[:,3]*dd<0)&(x[:,4]*dd>0)
            r.update(order=order, opposite=slopes, both=order&slopes,
                     separated=carry[:,[0,3]].max(1)<carry[:,[1,2]].min(1),
                     clipped=(abs(a)*(6/9)>=1).any(1),pos=x[:,5]>0)
            rows[arm,t] = r
            RAW['scalar'+arm+str(t)] = np.column_stack([r[k] for k in ('S','order','opposite','separated','pos')])
        if arm=='zero':
            assert not data[arm+'8192'][:,3:].any()
    table('scalar t8192',{k:rows[k,8192] for k in SCALARS},
          ['acc','S','low','high','order','opposite','separated','clipped','pos','T','min','CE'])
    for key in ('paired','pulse','reverse','both'):
        table('times '+key,{age:rows[key,age] for age in SCALAR_AGES},['acc','S','order','opposite','pos','T','min'])
    S=lambda k,t=8192:rows[k,t]['S']
    unpaired=metrics(expand(data['freeodd']),'P')['S']
    report('P3-coordinate',
           {'centered':S('paired'),'overAnti':diff(S('paired'),S('anti')),
            'overOrdinary':diff(S('paired'),S('uncentered')),'overQ':diff(S('paired'),S('opposite')),
            'freeOdd':unpaired,'randomC':S('random')},
           {'centered':('>',.80),'overAnti':('>',.25),'overQ':('>',.60)},1997002)
    print('Original >.02 structure test included in stronger centered >.80. Free independent signs also reported.')
    pulse = {'fixedHit':(S('fixed',4096)==(dd>0)), 'aligned':S('pulse',4096), 'alignedQ':S('pulseQ',4096),
             'reverse':S('reverse',4096),'bothStateSigns':rows['pulse',4096]['both'],
             'overCommon':diff(S('pulse',4096),S('both',4096)),
             'overLarge':diff(S('pulse',4096),S('large',4096))}
    report('P3-pulse',pulse,{'fixedHit':('>',.90),'aligned':('>',.95),'alignedQ':('>',.95),
                             'reverse':('<',.05),'bothStateSigns':('>',.90)},1997003)
    for key, bad in [('aligned',~pulse['aligned']),('reverse',pulse['reverse']),('fixed',~pulse['fixedHit'])]:
        print('seed exceptions',key,seeds[bad])
    transfer = dict(np.load(root/'transfer.npz'))
    rows_t={key:metrics(value,'P') for key,value in transfer.items()}
    table('released 8192',rows_t,['S','acc','T','CE'])
    report('P3-transfer',{'atCut':S('pulse',1024), 'Oonly':rows_t['O1024']['S'],'Ronly':rows_t['R1024']['S'],
                          'overR':diff(rows_t['O1024']['S'],rows_t['R1024']['S']),
                          'both':rows_t['full1024']['S']}, {'atCut':('<',.1),'overR':('>',.60)},1997004)
    RAW.update({'release'+k:v['S'] for k,v in rows_t.items()})
    RAW['scalarPulse'] = data['pulse8192']


def varied_logits(x,d1,d2,grid):
    w=with_channel(x,d1)
    a,r,o=unpack(w)
    late=unpack(with_channel(x,d2))[1]
    h=np.maximum(a[:,None]*SIGNS[None,:,:1]*grid[:,None,:1],0.)
    k=np.maximum(a[:,None]*SIGNS[None,:,1:]+h@r.swapaxes(1,2),0.)
    q=k@late.swapaxes(1,2)
    tails=grid[:,None,[2,1,1,2]]*np.sign(TAIL)
    return decode(q,a,o,tails)


def extra(root,seeds,variant=False):
    task_id = 'variant' if variant else 'channel'
    raw=dict(np.load(root/(task_id+'.npz')))
    q,m,r,grid,d=task(seeds,variant)
    tags=SPLITS+('kk','nn','xx','ppQ')
    arms = {key:(d[key[0]],d[key[1]]) for key in tags}
    if not variant:
        for alpha in TILTS:
            a=direction(m,r,alpha)
            arms[f't{alpha}']=(a,a)
    RAW[task_id+'seeds']=seeds
    rows={}
    for tag,(a,b) in arms.items():
        results=[]
        for t in (256,1024,2048,4096,8192):
            x=raw[tag+'_'+str(t)]
            z=varied_logits(x,a,b,grid)
            y=metrics(None,'Q' if tag=='ppQ' else 'P',z)
            results.append(y)
        g=raw[tag+'_grad'][:,24]
        rows[tag]=dict(grad=abs(g),height=abs(x[:,24]),early=results[2]['S'],primary=results[3]['S'],**results[-1])
        RAW[task_id+tag]=np.column_stack([x['S'] for x in results])
    table(task_id,rows,['grad','height','early','primary','S','acc','T','min','CE'])
    delta = abs(raw['pp_grad']-raw['mm_grad'])
    print('max pp/mm initial displacement gradient mismatch',delta.max(),'D norm',
          np.max(abs(np.linalg.norm(d['p'],axis=(1,2))-1)))
    assert delta.max()<1e-13
    S=lambda k:rows[k]['primary']
    values={'pp':S('pp'),'vsMM':diff(S('pp'),S('mm')),'vsGG':diff(S('pp'),S('gg')),
            'pmOverMM':diff(S('pm'),S('mm')),'mpOverMM':diff(S('mp'),S('mm')),
            'g0OverGG':diff(S('g0'),S('gg')), 'overFixed':diff(S('pp'),S('kk')),
            'fixed':S('kk'),'noleak':S('nn')}
    gates={'pp':('>',.60),'vsMM':('>',.40)} if variant else {
        'pp':('>',.90),'vsMM':('>',.75),'vsGG':('>',.75),'pmOverMM':('>',.50),
        'mpOverMM':('>',.50),'g0OverGG':('>',.50)}
    report('P3-'+task_id,values,gates,1997005+int(variant))
    for tag in ('pp','mm','pm','mp','gg','g0'):
        x=raw[tag+'_8192']
        a=d[tag[0]]
        def classify(b):
            return strict(varied_logits(x,a,b,grid)).all(1)
        print('second-use substitution '+tag,'to p m g zero',*[classify(d[k]).mean() for k in 'pmg0'])
    if not variant:
        for tag in ['pp','mm','mp','pm','gg']:
            RAW['weights'+tag]=raw[tag+'_8192']
        RAW['angles']=m

def full_scores(root, seeds):
    data=dict(np.load(root/'full.npz'))
    q, _, _, _, _=task(seeds)
    net=expand(q[:,:24])
    c=contrast(net)
    a, r, o=unpack(net)
    expected=-1./6*(a*q[:,8:12])[:,:,None]*a[:,None]
    print('symmetric P-Q force max errors R, others',abs(c[:,4:20]-expected.reshape(-1,16)).max(),
          abs(np.c_[c[:,:4],c[:,20:]]).max())
    np.testing.assert_allclose(c[:,4:20],expected.reshape(-1,16),atol=1e-15)
    other=net.copy()
    other[:,[21,22,29,30]]=[1.5,-1.5,-1.5,1.5]
    np.testing.assert_allclose(c,contrast(other),atol=1e-15)
    rows={tag:metrics(w,tag[0] if tag[0] in 'PQN' else 'P') for tag,w in data.items()}
    table('full from structured',rows,['acc','S','low','high','T','min','CE'])
    p=data['P8192']
    a,r,o=unpack(p)
    a2,r2,o2=unpack(data['Q8192'])
    err=np.column_stack([abs(a-a2).max(1), abs(r[:,::-1]-r2).max((1,2)), abs(o-o2).max((1,2))])
    print('P to Q parameter max error quantiles 50/95/100% a, reversed R, O',np.quantile(err,[.5,.95,1],axis=0))
    h,k,q=prefix(p)
    even = (q+q[:,:,::-1])*.5
    h2 = (h@r.swapaxes(1,2))
    h2 = np.maximum((h2+h2[:,:,::-1])*.5+SIGNS[None,:,1:]*a[:,None],0.)
    q2=h2@r.swapaxes(1,2)
    both=(q2+q2[:,:,::-1])*.5
    early = np.maximum(h@r2.swapaxes(1,2)+SIGNS[None,:,1:]*a[:,None],0.)@r.swapaxes(1,2)
    late = k@r2.swapaxes(1,2)
    z=logits(p).reshape(-1,4,4,3)
    # Early swap flips sign of token 1. Late swap flips token 3 and exchanges 0 and 2.
    pre=decode(early,a,o).reshape(-1,4,4,3)
    post=decode(late,a,o).reshape(-1,4,4,3)
    match_pre=(pre.argmax(3)==z[:,[2,3,0,1]].argmax(3)).mean((1,2))
    match_post=(post.argmax(3)==z[:,:,::-1,::-1].argmax(3)).mean((1,2))
    vals={'P4096':rows['P4096']['S'],'Q4096':rows['Q4096']['S'],
          'overPlus':diff(rows['P8192']['S'],rows['plus']['S']),
          'evenOnly':strict(decode(even,a,o)).all(1),'removeBoth':strict(decode(both,a,o)).all(1),
          'oddOnly':strict(decode(q-even,a,o)).all(1),'earlyMatch':match_pre,'lateMatch':match_post,
          'earlyQ':strict(pre.reshape(-1,16,3),1).all(1),'lateP':strict(post.reshape(-1,16,3)).all(1)}
    report('P3-full',vals,{'P4096':('>',.85),'Q4096':('>',.85),'overPlus':('>',.60),
           'evenOnly':('>',.85),'removeBoth':('<',.05),'earlyMatch':('>',.95),'lateMatch':('>',.95)},1997007)
    RAW.update({'structured'+k:v['S'] for k,v in rows.items()})
    RAW['structuredP']=p


if __name__=='__main__':
    root=CACHE/sys.argv[1]
    pilot=sys.argv[1]=='pilot'
    ids=lambda s,n:np.arange(1998000,1998016) if pilot else np.arange(s,s+n)
    paired_scores(root,ids(1988200,1024))
    extra(root,ids(1989300,1024))
    extra(root,ids(1990400,512),True)
    full_scores(root,ids(1989300,1024))
    verdict()
    np.savez_compressed(root/'structure.npz',**RAW)
