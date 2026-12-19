"""Recompute every estimate from stored arrays."""
import platform
import sys
import numpy as np
import scipy
import torch
from base import ROOT,PIN,load,digest,BOOT
import diagnostics
import finite
import prediction
import intervention
import pressure
import endpoint
import persistence
import ring
import force
from metrics import CHECKS,SCORE,CHANGE,bound,NB

def first_test(dat):
    finite.report(dat)
    mask=dat['points'][:,0]==0
    positive=dat['avg'][mask]>0
    l=dat['points'][mask,3]
    from base import STAR
    hit=(positive==(dat['cart'][mask]>0)).mean()
    bound('P1 finite negative root sign',hit,'>',.90)
    bound('P1 gain over L*',hit-np.mean(positive==(l>STAR)),'>',.10)
    bound('P1 gain over zero',hit-np.mean(positive==(l>0)),'>',.25)
    fold=load(ROOT/'fold.npz')
    print('Independent 32768-batch fold check, group, α, root, L, prediction, observation, 1.96 SE')
    print(np.column_stack([fold['points'],fold['cart'],fold['avg'],1.96*fold['se']]))
    signs=(fold['avg']>0)==np.tile([False,True,False],2)
    bound('P1 finite two-positive-root signatures',signs.sum(),'>',5)

def work(data):
    """Executed updates for the saved data, including duplicate prefixes and block overrun."""
    from paths import START,WARM,H
    from jobs import DRAWS
    from late import LAST
    s=data['screen']
    active=s['aligned']
    budget=WARM-START
    tocut=s['t'][active]-START
    overrun=np.minimum(budget,512*((tocut+511)//512))
    u=s['u']&(s['stop']>0)
    t=s['t'][s['take']]
    count=lambda name:len(data[name]['i'])
    real=dict(finite=57*4096+6*32768,prefix=len(s['seed'])*START+overrun.sum(),
              U=len(data['blind']['seed'])*budget+(WARM-s['t'][u]).sum(),
              paired=2*H*len(t),signed=2*count('swap')*512*len(intervention.ALL),
              timing=2*count('timing')*512*len(intervention.TIMING),
              pressure=2*count('release')*1024*len(pressure.CROSS),
              brackets=count('bracket')*H*len(persistence.ARMS),
              readout=2*len(data['ring']['key'])*192*len(ring.ARMS),
              late=2*(LAST-t-H).sum(),control=(LAST-WARM)*sum(
                  len(data[k]['seed']) for k in ('complement','unaligned') if k in data))
    real['force']=len(data['force']['key'])*force.M*(256+2*2*384)
    polar=dict(paired=len(t)*H*sum(DRAWS),signed=count('predict')*20*64*20,
               pressure=count('pressure')*24*1024,brackets=count('bracketpred')*4*6*H)
    print('Batch gradient evaluations excluding pilots and checks, reused minibatches count per arm')
    print({k:int(v) for k,v in real.items()},'total',sum(real.values()),'examples',1024*sum(real.values()))
    print('Forecast update evaluations excluding the screen, static clocks and checks',polar,'total',sum(polar.values()))

def report():
    np.set_printoptions(precision=7,suppress=False,linewidth=180)
    print('self-bifurcation a7b07172574e89f8; M2,2, 10 parameters. Native FP64.')
    print('Python',sys.version,'machine',platform.machine(),'numpy',np.__version__,
          'scipy',scipy.__version__,'torch',torch.__version__)
    print('Training kernels and cone solver',PIN)
    print('sha256(name, shape, dtype, C-order array bytes) sorted by array name')
    data={}
    for file in sorted(ROOT.glob('*.npz')):
        obj=load(file)
        print(file.name,digest(obj),{k:tuple(v.shape) for k,v in obj.items()})
        data[file.stem]=obj
    print('Seeds, cohorts, recipe and interventions specified with the results and run scripts.')
    print('Intervals 95% percentile,',NB,'resamples by start PCG64',BOOT,
          'paired repeats and all arms, fixed forecasts, pointwise no multiplicity adjustment.')
    print('For conditional differences resample starts together. Forecast seed uncertainty is conditional.')
    print('Continuous angular score fields',SCORE)
    print('Transition fields',CHANGE)
    s=data['screen'];v=data['observe'];u=data['blind']
    work(data)
    first_test(data['finite'])
    diagnostics.incidence(s,u,v)
    diagnostics.local(s,v)
    prediction.score(s,v,data['forecast'])
    intervention.effects(s,v,data['swap'],data['predict'],data['timing'])
    pressure.pressure_report(s,v,data['pressure'],data['release'])
    endpoint.endpoints(s,v)
    endpoint.persistence(s,v,u,data['late'],data['complement'])
    if 'unaligned' in data:
        endpoint.coverage(s,v,u,data['late'],data['complement'],data['unaligned'])
    if 'ring' in data:
        ring.report(data['ringpred'],data['ring'],np.column_stack([s['seed'],s['p']]))
    if 'bracket' in data:
        persistence.longer(s,v,data['bracketpred'],data['bracket'])
    force.report(data['forcepred'],data['force'])
    print('\nRegistered numerical checks repeated for audit. Nested cutoffs are not independent tests.')
    for name,state in CHECKS:
        print(state,name)

if __name__=='__main__': report()
