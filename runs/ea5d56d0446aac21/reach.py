"""Exploratory horizon stress. Eight independent trajectories and their common-batch control."""
import sys,time
from report import band,boot,data,f1,ratio,fmt,sign
from study import *
from path import repair
H=(1,2,4,8,16,32,64)
TAGS=['mean8','wide','one','drift','velocity','mean2','mean4']
MEASURES=['actual','condL','condJump','meanL','meanJump',*TAGS]

def predict(g,i,step,return_bank=False):
    d,n=sz(g)
    seed=raw(g)[0][i]
    one=[seed.copy() for _ in range(8)]
    wide,coast=seed.copy(),seed.copy()
    batch=inputs(g,i,8,H[-1]*8).reshape(H[-1],8,1024,n)
    trace=[]
    for t,xb in enumerate(batch,1):
        age=AGES[g]+t-1
        for j,x in enumerate(xb):
            one[j]=adam(one[j],grad(one[j][0],d,x),d,age)
        if not return_bank: wide=adam(wide,grad(wide[0],d,xb.reshape(-1,n)),d,age)
        if not return_bank: coast=adam(coast,np.zeros_like(coast[0]),d,age)
        if t in H:
            diffs=np.array([q[0].astype(float)-seed[0] for q in one])
            if return_bank:
                trace.append(diffs)
                continue
            trace.append(np.stack([diffs.mean(0),wide[0].astype(float)-seed[0],diffs[0],coast[0].astype(float)-seed[0],
                                   step*t,diffs[:2].mean(0),diffs[:4].mean(0)]))
    return np.stack(trace)

def lock(g,count):
    f=data(g,'forecast')
    forecast=[]
    now=time.monotonic()
    for i in range(count):
        forecast.append(predict(g,i,f['steps'][i,0]))
        if i==0 or (i+1)%16==0: print('forecast',i+1,round(time.monotonic()-now,2))
    save(TMP/f'reach{g}.npz',pred=np.stack(forecast),ids=f['ids'][:count])
    print('reach SHA256',digest(*forecast))

def test(g,count,size):
    from live import train
    z=np.load(TMP/f'reach{g}.npz')
    assert len(z['ids'])==count
    pred=z['pred']
    now=time.monotonic()
    scores=[]; true=[]; pos=[]; loc=[]
    for i in range(count):
        dz,g0,diff=train(g,i,9,H)
        assert diff[-3]<2.e-5
        p=Prefix(raw(g)[0][i,0].astype(float),draw(g,i,7,size),sz(g)[0])
        vals=[]; errs=[]
        for actual,paths in zip(dz,pred[i]):
            ends=[p.full(m)[0] for m in paths]
            models=[p.base,p.full(actual)[0],p.linear(actual),repair(p,actual)[1],
                    p.linear(paths[0]),repair(p,paths[0])[1],*ends]
            a,_=p.sweep(models)
            vals.append(a.mean(1))
            errs.append(np.r_[abs(a[:,:,0]-a[:1,:,0]).mean(1),abs(a[0,:,0]).mean()])
        scores.append(np.stack(vals))
        loc.append(np.stack(errs))
        true.append(dz)
        pos.append(np.stack([norm(dz[:,None])[:,0,:].repeat(len(TAGS),axis=1),
                             norm(pred[i]).squeeze(-1),
                             np.sum(unit(pred[i])*unit(dz[:,None]),axis=-1),
                             norm(pred[i]-dz[:,None]).squeeze(-1)],axis=2))
        if i==0 or (i+1)%16==0: print('realized',i+1,round(time.monotonic()-now,2))
    out=HOME if g==0 and count==128 else TMP
    save(out/f'realized{g}.npz',scores=np.stack(scores),locations=np.stack(loc),position=np.stack(pos),ids=z['ids'],
         known=np.array(digest(pred)),paths=np.array(digest(*true)),size=np.array(size))

def report(g):
    z=data(g,'realized')
    x=z['scores']
    q=z['position']
    B=boot(len(x),5209960+g)
    print('Exploratory reach. Group',g,'n',len(x),'prefixes',z['size'],'horizons',H)
    print('forecast SHA256',z['known'],'post SHA256',z['paths'])
    for t,h in enumerate(H):
        print('Horizon',h,'native switch mass',band(B@x[:,t,0,2]))
        sub=(B@x[:,t,:,:6].reshape(len(x),-1)).reshape(len(B),len(MEASURES),6)
        F=f1(sub)
        WW=f1(sub,4)
        print('Method F1 [95%], wrong→wrong F1, prefix G MAE/0, start G sign, G and A start MSE/0, step cosine and SSE/0')
        for j,name in enumerate(MEASURES):
            f=x[:,t,j,:2]
            y=x[:,t,0,:2]
            relerr=z['locations'][:,t,j].sum()/z['locations'][:,t,-1].sum()
            s=[WW[0,j],relerr,sign(f[:,0],y[:,0]).mean(),*(((f-y)**2).sum(0)/(y*y).sum(0))]
            if j>=5:
                v=q[:,t,j-5]
                s+=[v[:,2].mean(),np.sum(v[:,3]**2)/np.sum(v[:,0]**2)]
            print(name,band(F[:,j]),fmt(s))
        print('mean8 F1 margin over one, wide',*[band(F[:,5]-F[:,j]) for j in (7,6)])

if __name__=='__main__':
    action=sys.argv[1]
    dict(lock=lock,test=test,report=report)[action](*map(int,sys.argv[2:]))
