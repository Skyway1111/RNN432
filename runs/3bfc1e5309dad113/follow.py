"""Prospective polarity and analytic final-token confirmation summaries."""
import sys
import numpy as np
import report
from archive import gather,validate
from measure import FIELDS
from polarity import BASELINES
from report import PIVOT,line,matrix,signs,gain
from spec import STEPS,R,load
from tails import NAMES


def compare(p,o,s):
    print('\nExploratory. Add real teaching only on the final channels of one input sign, fixed at fork.')
    pred=p['pred']
    gap=s['scores'].mean(3)
    delta=gap[:,0]-gap[:,1]
    k=PIVOT
    for i,(key,level) in enumerate((('D',.65),('H',.60))):
        t=delta[:,k,FIELDS.index(key):FIELDS.index(key)+1]
        primary=signs(pred[:,k,i:i+1],t)
        line('polarity '+key+' sign',primary,level)
        gain('polarity '+key+' gain vs zero',pred[:,k,i:i+1],0.,t)
        for j,name in enumerate(BASELINES):
            line('polarity '+key+' sign gain vs '+name,primary-signs(p['controls'][:,j:j+1],t))
        for j in (0,1):
            v=gap[:,j,k,FIELDS.index(key)]
            line('polarity '+key+' +32 actual '+'+-'[j],v)
        line('polarity '+key+' +32 forecast ±',pred[:,k,i])
        line('polarity '+key+' +32 actual ±',t[:,0])
    print('time, predicted D H, actual D H L R10 CE, R signs, sign crossings + and −')
    for i in range(o['w'].shape[2]):
        a,b=o['w'][:,0,i],o['w'][:,1,i]
        bits=p['positive']
        y=delta[:,i]
        params=(a[:,R]-b[:,R])
        print(STEPS[i],matrix([*pred[:,i].mean(0),*(y[:,FIELDS.index(key)].mean()
                              for key in ['D','H','L','R10','CE']),
                              signs(p['motion'][:,i],params).mean(),
                              np.mean((a[:,:16]>0)!=bits),np.mean((b[:,:16]>0)!=bits)]))
    for key in ['D','H','L','R10','CE','acc','R9']:
        line('polarity + minus − end '+key,delta[:,-1,FIELDS.index(key)])


def analytic(rows):
    print('\nExtra exact integration over final token. D R10 H L.')
    s=rows['scores']
    z=s.mean(1)
    for i,name in enumerate(NAMES):
        print(name,matrix(z[:,i].mean(0)))
    for i,j in ((0,1),(0,2),(0,3),(0,4),(0,5),(8,9),(10,11)):
        for k,name in enumerate(('D','R10','H','L')):
            line('integrated '+NAMES[i]+'−'+NAMES[j]+' '+name,z[:,i,k]-z[:,j,k])
    for i in range(2):
        print('panel',i,'A−C, N−T, Nend−Tend, N−bottomH, N−topH')
        for a,b in [(8,9),(0,1),(10,11),(0,4),(0,5)]:
            print(matrix((s[:,i,a]-s[:,i,b]).mean(0)))
    upper=z[:,4,2]-z[:,5,2]
    line('integrated H spread',upper)
    for i,name in ((2,'D'),(6,'instant')):
        line('integrated H spread vs '+name,upper-(z[:,i,2]-z[:,i+1,2]))


if __name__=='__main__':
    dev='dev' in sys.argv
    def get(stage):
        if dev:
            return {k:np.stack([v,v]) for k,v in load(stage,972980).items()}
        return gather(stage)
    p,o,s,t=map(get,('ppred','pol','pscore','tail'))
    n=len(p['positive'])
    rng=np.random.default_rng(973124)
    report.DRAWS=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)])/n
    validate('pscore',s)
    validate('tail',t)
    compare(p,o,s)
    analytic(t)
