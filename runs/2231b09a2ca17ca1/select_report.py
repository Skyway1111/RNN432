"""Which assignments help the intended slot? Which covariance directions were necessary?"""
from cohort import *
from paired import Table,mean,signs

SLOT = ('choice','hit','wrong1','wrong3','pick1','true','max','third','mean','std','norm','linear')
PAIRS = [('P','Q'),('DP','DQ'),('PD','QD'),('D/P','D/Q'),('D/DP','D/DQ'),
         ('DPo','DQo'),('DPh','DQh'),('X','Y'),('G','Z')]
CONTROL = ('','s','l','r','o','h')


def model(d,t,a):
    return d['w'][:,list(d['arms']).index(a),list(d['steps']).index(t)].astype(float)


def difference(d,t,pair):
    i,j=pair
    return model(d,t,i)-model(d,t,j)


def geometry():
    b=load(ROOT/'birth.npz')
    b['arms']=b.pop('methods')
    m=load(ROOT/'main_early.npz')
    s=load(ROOT/'select_early.npz')
    for k in (m,s):np.testing.assert_array_equal(k['mask'],b['mask'])
    n=len(b['mask'])
    tab=Table(n,BOOT+4)
    print('P4 weights. contrast name, forecast method and signs cosine relative MSE W R O')
    for t in [512,1024]:
        for d,pair in [(m,'CD'),(m,'AB'),(s,'PQ'),(s,('DP','DQ')),(s,('DPo','DQo')),(s,('DPh','DQh')),(s,('PD','QD'))]:
            name='-'.join(pair)
            truth=difference(d,t,pair)
            if d is m:
                models={'full':difference(b,t,pair),'s':difference(b,t,('s'+pair[0],pair[1] if pair=='CD' else 'sB'))}
                if pair=='CD':models['l']=difference(b,t,('lC','D'))
            else:
                models={mode or 'full':difference(b,t,(mode+'P',mode+'Q')) for mode in CONTROL}
            for mode,pred in models.items():
                vals=[]
                for sl in (slice(None),slice(16,272),slice(272,None)):
                    raw,obs=pred[:,sl],truth[:,sl]
                    vals.extend([signs(raw,obs).mean(),np.vdot(raw,obs)/(np.linalg.norm(raw)*np.linalg.norm(obs)),
                                 np.sum((raw-obs)**2)/np.sum(obs**2)])
                print(t,name,mode,np.round(vals,5))
            p=models['full']
            err=(p-truth)**2
            if (t==512 and name in ('C-D','P-Q','DP-DQ')) or (t==1024 and name=='A-B'):
                threshold={'C-D':.25,'P-Q':.75,'DP-DQ':.50,'A-B':np.inf}
                signR={'C-D':-np.inf,'P-Q':.66,'DP-DQ':.70,'A-B':.60}
                tab.ratio(f'{t} {name} all W relative MSE',err,truth**2,upper=threshold[name])
                tab.add(f'{t} {name} R sign',signs(p[:,16:272],truth[:,16:272]),signR[name])
                tab.add(f'{t} {name} O sign',signs(p[:,272:],truth[:,272:]),.85 if name=='DP-DQ' else -np.inf)
                for mode in ('s','l','r'):
                    if mode in models:
                        tab.ratio(f'{t} {name} full / {mode} all W MSE',err,(models[mode]-truth)**2,
                                  upper=1 if name in ('DP-DQ','P-Q') else np.inf)
            if d is s and name=='DP-DQ':
                o=difference(d,t,('DPo','DQo'))
                h=difference(d,t,('DPh','DQh'))
                tab.ratio(f'{t} {name} observed O only residual',(truth-o)**2,truth**2)
                tab.ratio(f'{t} {name} observed hidden only residual',(truth-h)**2,truth**2)
                tab.ratio(f'{t} {name} additive mediation residual',(truth-h-o)**2,truth**2)
            if d is s and name in ('DPo-DQo','DPh-DQh'):
                z=models[pair[0][-1]]
                tab.ratio(f'{t} {name} partial forecast MSE',(truth-z)**2,truth**2)
    tab.report()


def slots(repeat=False):
    d=load(ROOT/('select_rep.npz' if repeat else 'select_res.npz'))
    b=load(ROOT/('expected_repeat.npz' if repeat else 'expected.npz'))
    np.testing.assert_array_equal(b['mask'],d['mask'])
    color=colors(d['mask'])
    n=len(color)
    tab=Table(n,BOOT+5)
    print('P4 selective outcomes n',n,'repeat',repeat)
    def effect(q,t,pair):
        arms,steps=list(q['arms']),list(q['steps'])
        return color[:,None,:]*(q['data'][:,steps.index(t),arms.index(pair[0])]-q['data'][:,steps.index(t),arms.index(pair[1])])
    print('signed lift, columns',*SLOT)
    for t in d['steps']:
        for pair in PAIRS:
            print(t,'-'.join(pair),np.round(effect(d,t,pair).mean((0,2)),6))
    def take(k,t,key):
        return effect(d,t,PAIRS[k])[:,SLOT.index(key)]
    for j,key,cut in [(0,'hit',.001),(1,'hit',.002),(1,'norm',.002)]:
        tab.add(f'512 {PAIRS[j]} lift {key}',take(j,512,key),cut)
    for key in ('hit','norm'):
        for j in (2,4):
            tab.add(f'512 v-only minus {PAIRS[j]} {key}',take(1,512,key)-take(j,512,key),0)
    tab.add('512 norm O-only minus hidden',take(5,512,'norm')-take(6,512,'norm'),0)
    tab.add('1024 v-only score std lift',take(1,1024,'std'),.005)
    tab.add('1024 v-only score mean lift',take(1,1024,'mean'),upper=-.003)
    for t in (512,1024):
        for i in range(len(PAIRS)):
            for key in ('choice','hit','norm'):
                tab.add(f'{t} {PAIRS[i]} lift {key}',take(i,t,key))
        for k in ('hit','norm','std','linear'):
            tab.add(f'{t} closest vs far {k}',take(0,t,k)-take(8,t,k))
            tab.add(f'{t} closest vs A {k}',take(0,t,k)-take(7,t,k))
        tab.report()
        print('forecast slot-level contrasts. Ties half for sign, strict negative for exception')
        for j in (0,1,5,6):
            q=effect(d,t,PAIRS[j])
            mode=('', '', '', '', '', 'o','h')[j]
            f=effect(b,t,(mode+'P',mode+'Q'))
            for k in ('hit','choice','norm','true','std','linear'):
                i=SLOT.index(k)
                u,v=q[:,i],f[:,i]
                label=f'{t} {PAIRS[j]} {k}'
                base=signs(1,u)
                hit=signs(v,u)
                same=(u<0)&(v<0)
                if t==512 and j<2:
                    gate=.87 if j==1 and k=='norm' else -np.inf
                    tab.add(label+' sign',hit,gate)
                    gate=(.02 if j==0 else .08) if k=='choice' else -np.inf
                    tab.add(label+' over color sign',hit-base,gate)
                    gate={'hit':.55,'choice':.60}.get(k,-np.inf) if j==1 else -np.inf
                    tab.ratio(label+' negative precision',same,v<0,gate)
                    tab.ratio(label+' negative recall',same,u<0)
                    for alt in ('s','l','r'):
                        vf=effect(b,t,(alt+'P',alt+'Q'))[:,i]
                        tab.add(label+' sign over '+alt,hit-signs(vf,u))
                print(label,'obs pred, mean mse rel-zero, sign color/forecast, neg true/pred/intersection',
                      np.round([u.mean(),v.mean(),((u-v)**2).sum()/(u*u).sum(),
                                base.mean(),hit.mean(),(u<0).mean(),(v<0).mean(),same.mean()],7))
            if t==512 and j==1:
                i=SLOT.index('choice')
                for tag,pred in [('low',np.argmin),('high',np.argmax)]:
                    # Extreme examples picked only by the blind score, before checking response.
                    l,g=np.unravel_index(pred(f[:,i]),f[:,i].shape)
                    print('choice',tag,'by forecast: seed, slot(1-based), color, forecast, observed',
                          INIT+l,g+1,color[l,g],f[l,i,g],q[l,i,g])
        tab.report()


if __name__=='__main__':
    geometry()
    slots()
    slots(True)
