"""Exploratory accuracy specifically at the self-weight and principal sender of c+."""
from local_report import *
from cohort import INIT

FOCUS=('self','sender')


def indices(w):
    k=np.array([sites(unpack(x)) for x in w.reshape(-1,432)]).reshape(w.shape[:-1]+(2,))
    c,j=k[...,0],k[...,1]
    return np.stack((17*c,16*c+j),-1)


def local(repeat):
    src=load(ROOT/'prefix.npz')
    f=local_forecasts()
    z=load(ROOT/('local_repeat.npz' if repeat else 'local_obs.npz'))
    n=len(z['var'])
    idx=indices(src['state'][:n,:,0])
    take=lambda x:np.take_along_axis(x,idx,-1)
    t=Table(n,BOOT+60)
    a=f['full'][:n,:,:,:,R].astype(float)
    b=z['var'][...,R].astype(float)
    print('Pulse-chosen R entries at common N, ages',*AGES,'n',n)
    pool=[]
    for pair in ('AB','CH','PQ','CF','CL','DL'):
        k=[BRANCH.index(arm) for arm in pair]
        raw=relative(a,k)
        truth=relative(b,k)[:,:,2]
        pred=take(raw[:,:,2])
        actual=take(truth)
        scalar=np.broadcast_to(truth.mean(-1,keepdims=True),actual.shape)
        if pair in CONT:pool.append(np.stack((actual,pred,scalar,take(raw[:,:,0]))))
        for l,name in enumerate(FOCUS):
            y,p,s=actual[...,l],pred[...,l],scalar[...,l]
            tag=f'{pair} {name}'
            t.add(tag+' sign',signs(y,p))
            t.ratio(tag+' MSE vs oracle constant',(y-p)**2,(y-s)**2)
            print(tag,'mean pred, observed by age',p.mean(0).round(5),y.mean(0).round(5))
        if pair=='AB':
            common=np.sign(np.sign(truth).sum(-1,keepdims=True))
            q=pred*common<0
            t.ratio('AB predicted contrary to majority precision',q&(actual*common<0),q)
            t.ratio('AB predicted contrary to majority recall',q&(actual*common<0),actual*common<0)
            # Examples ordered by the predicted magnitude, irrespective of outcomes.
            print('AB first four contrary calls ranked by predicted magnitude')
            for row in np.argsort(np.where(q,-abs(pred),np.inf),axis=None)[:4]:
                i,h,c=np.unravel_index(row,q.shape)
                print(INIT+i,AGES[h],FOCUS[c],'R zero-index',divmod(int(idx[i,h,c]),16),
                      'majority',common[i,h,0],'pred and obs',pred[i,h,c],actual[i,h,c])
    y,p,s,one=np.stack(pool,-1)
    for j,key in enumerate(FOCUS):
        part=lambda x:x[:,:,j]
        t.add('all '+key+' sign',part(signs(y,p)))
        t.ratio('all '+key+' MSE vs oracle',part((p-y)**2),part((s-y)**2))
        t.ratio('all '+key+' MSE vs +1',part((p-y)**2),part((one-y)**2))
    t.report()


def birth():
    f=load(ROOT/'birth.npz')
    z=load(ROOT/'select_early.npz')
    n=len(f['mask'])
    t=Table(n,BOOT+61)
    idx=indices(f['w'][:,list(f['methods']).index('D'),0])
    def delta(d,a,b):
        arms=list(d['arms'] if 'arms' in d else d['methods'])
        u=d['w'][:,:,0,R].astype(float)
        return np.take_along_axis(u[:,arms.index(a)]-u[:,arms.index(b)],idx,-1)
    for name in ('','D'):
        y=delta(z,name+'P',name+'Q')
        p=delta(f,'P','Q')
        for j,k in enumerate(FOCUS):
            tag=f'512 {name}P−{name}Q {k}'
            t.add(tag+' abs measured shift',abs(y[:,j]))
            t.add(tag+' sign',signs(p[:,j],y[:,j]))
            for prefix in ('','s','l','r'):
                rival=0 if not prefix else delta(f,prefix+'P',prefix+'Q')[:,j]
                t.ratio(tag+' MSE vs '+(prefix or 'zero'),(p[:,j]-y[:,j])**2,(rival-y[:,j])**2)
            for val,label in [(-abs(p[:,j]),'strongest'),(p[:,j]*y[:,j],'worst reversal')]:
                i=val.argmin()
                print(tag,label,INIT+i,'R zero-index',divmod(int(idx[i,j]),16),'pred and obs',p[i,j],y[i,j])
    t.report()


if __name__=='__main__':
    local(False)
    local(True)
    birth()
