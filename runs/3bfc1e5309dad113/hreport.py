"""Compare prospective high-event choice forecasts and their matched interventions."""
import sys
import numpy as np

from archive import gather,validate
from measure import FIELDS
from spec import H_MASKS,MASKS,STEPS,load
import report
from report import PIVOT,effects,gain,line,matrix,order,signs


def choices(p,h,o,x,s,y):
    rng=np.random.default_rng(973124)
    n=len(h['pred'])
    report.DRAWS=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)])/n
    pred=h['pred']
    z=s['scores'].mean(3)
    all_masks=np.concatenate([z[:,8:16,:6],y['scores'].mean(3)],axis=1)
    actual=z[:,7:8,:6]-all_masks
    edit=actual[:,:,:,FIELDS.index('H')]
    j=PIVOT
    print('\nSecondary. Old leader strict wins conditional on a record. 16384×2 orientations forecast.')
    print('H means N−mask. Now selects on the instantaneous rather than +32 adjoint.')
    values=edit[:,:,j]
    for i,name in enumerate(H_MASKS):
        line(f'H N−{name} +32',values[:,8+i],0 if i<2 else None,'<' if i==0 else '>')
    hit=values[:,9]-values[:,8]
    line('H upper−lower +32',hit,.005)
    for i,name in ((10,'instant H'),(0,'D'),(12,'matched H'),(6,'matched D')):
        cut=0 if i in (10,0) else None
        line('H spread minus '+name,hit-(values[:,i+1]-values[:,i]),cut)
    for k in (0,j,5):
        for i,name in enumerate(MASKS+H_MASKS):
            a=actual[:,i,k].mean(0)
            print('mask',name,'+',STEPS[k],'predH,τ1,obsH,R10,L,Pair,old2H,D',
                  matrix([*pred[:,:,k,i].mean(0),a[2],a[1],a[3],a[4],a[5],a[0]]))
    for i,name in enumerate(H_MASKS):
        print(name,'sum raw/adjusted gradient norms +32',matrix(x['dose'][:,i,j].mean(0)))
        for field in ('H','L','R10','old2H','D','CE','acc','R9','H9'):
            line(name+' '+field+' +32',actual[:,8+i,j,FIELDS.index(field)])
    y0=values[:,8:10]
    for cols,desc in ((slice(0,6),'D masks'),(slice(8,12),'H masks'),(slice(None),'all')):
        v=values[:,cols]
        model=pred[:,0,j,cols]
        line(desc+' H sign',signs(model,v))
        gain(desc+' H gain vs zero',model,0.,v)
        gain(desc+' H gain vs tau1',model,pred[:,1,j,cols],v)
    into=effects(z[:,:8,j,FIELDS.index('H')])
    a=order(into)
    forecast=h['main'][:,0,j]
    ranking=signs(order(forecast),a)
    line('H main +32 ordering',ranking,.6)
    line('H main ordering vs instant',ranking-signs(order(h['main'][:,0,0]),a))
    base=(p['split'][:,:,j]*p['parts'].sum(1)[:,None]).sum(-1)
    line('H main ordering vs D',ranking-signs(order(base),a))
    line('H main ordering vs tau1',ranking-signs(order(h['main'][:,1,j]),a))
    gain('H main gain vs zero',forecast,0.,into)
    print('H main B L O +32 predicted',matrix(forecast.mean(0)),'observed',matrix(into.mean(0)))
    for i in [0,1]:
        for j0 in [0,1,8,9,10,11]:
            b=s['scores'][:,7,j,i,2]
            e=s['scores'][:,8+j0,j,i,2] if j0<8 else y['scores'][:,j0-8,j,i,2]
            print('H panel',i,(MASKS+H_MASKS)[j0],f'{(b-e).mean():.7f}')
    print('Per start bottomH/topH H forecast and measurement +32, bottomH and topH edge IDs.')
    for i in range(n):
        print(i,matrix([*pred[i,0,j,8:10],*y0[i]]),
              *(','.join(map(str,np.flatnonzero(v))) for v in h['masks'][i,:2]))


if __name__=='__main__':
    stages=('pred','hpred','out','hout','score','hscore')
    if 'dev' in sys.argv:
        data=[{k:np.stack([v,v]) for k,v in load(stage,972980).items()} for stage in stages]
    else:
        data=[gather(k) for k in stages]
        validate('hscore',data[-1])
    choices(*data)
