"""Short-horizon forecasts versus independent continuations of a common learner."""
from response import *
from paired import Table,mean,signs,display

R=slice(16,272)
O=slice(272,None)


def relative(x,indices):
    # V axes (start,age,horizon,treatment,site). Stabilize nearly silent coordinates.
    p,q=x[...,indices[0],:],x[...,indices[1],:]
    return (p-q)/(p+q+.02*(p+q).mean(-1,keepdims=True)+1.e-30)


def compare(pred,actual,part):
    out={}
    for label in CONT:
        use = [BRANCH.index(a) for a in label]
        full = relative(pred['full'][...,part],use)
        observed = relative(actual['var'][...,part],use)
        diagonal = np.broadcast_to(full[:,:,:1],full.shape)
        mode = relative(pred['cheap'][...,part],use)
        oracle = observed.mean(-1,keepdims=True)
        out[label] = dict(y=observed,full=full,diag=diagonal,mode=mode,oracle=oracle)
    return out


def pilot():
    f=load(CACHE/'local_fore.npz')
    z=load(CACHE/'local_trial.npz')
    print('all ages stiffness',np.quantile(f['stiff'],[0,.5,.9,1]))
    for site in (R,O):
        for label,row in compare(f,z,site).items():
            y=row['y']
            print(site,label,'full MSE / oracle mean, / diag, / mode and sign fraction biases')
            mse=lambda k:((y-row[k])**2).mean((0,3))
            print('means obs and pred horizon16',y[:,:,2].mean((0,2)).round(4),row['full'][:,:,2].mean((0,2)).round(4))
            print(np.round(np.stack([mse('full')/mse(k) for k in ('oracle','diag','mode')]+[signs(y,row['full']).mean((0,3))],2),3))


def ties(t,repeat):
    z=load(ROOT/('mid_repeat.npz' if repeat else 'mid.npz'))['metrics']
    assert len(z)==t.w.shape[1]
    print('ties by age and type. normalized same, other; raw same, other; incidence of reinforcement; midpoint and flip sign; changed masks')
    for j,age in enumerate(AGES):
        for k,label in enumerate('AB'):
            print(age,label,np.round(z[:,j,k].mean(0)[[0,1,2,3,5,7,8,16]],7))
    q=z[:,2:]
    for j,label in enumerate('AB'):
        t.add('normalized near minus other '+label,q[:,:,j,0]-q[:,:,j,1],upper=-.25)
        t.add('raw near minus other '+label,q[:,:,j,2]-q[:,:,j,3],upper=0)
    t.add('positive exception frequency',q[...,5])
    t.ratio('midpoint precision',q[...,12],q[...,10],.75)
    t.ratio('midpoint recall',q[...,12],q[...,11],.45)
    t.add('midpoint vs negative sign',q[...,7]-q[...,9],0)
    t.ratio('strict midpoint fails with gate change',q[...,17],q[...,17]+q[...,18],.60)
    t.ratio('positive exception with gate change',q[...,21],q[...,5])
    t.ratio('flip precision',q[...,15],q[...,13])
    t.ratio('flip recall',q[...,15],q[...,14])
    t.add('midpoint vs flip sign',q[...,7]-q[...,8])
    t.ratio('midpoint raw absolute error / zero',q[...,22],q[...,23])
    t.ratio('flip raw absolute error / zero',q[...,24],q[...,23])
    t.report()


def rho(t,f):
    q=f['rho']
    for j,age in enumerate(AGES):
        print('age',age,'centered rho R, record row, self, sender, O')
        for b,row in zip(BRANCH[2:],q[:,j].mean(0)): print(b,row.round(5))
    t.add('1024 A-B R variance ratio',q[:,0,0,0]-q[:,0,1,0],upper=-.15)
    t.add('1024 C-H R variance ratio',q[:,0,2,0]-q[:,0,3,0],.04)
    for j in (2,3):
        for idx,label,threshold in [(3,'H',-.10),(5,'L',-.5)]:
            t.add(f'{AGES[j]} C-{label} R variance ratio',q[:,j,2,0]-q[:,j,idx,0],upper=threshold)
    t.report()


if __name__=='__main__' and sys.argv[1]=='pilot':pilot()
