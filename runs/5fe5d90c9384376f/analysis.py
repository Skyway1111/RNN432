"""Selection, clinical controls on measurement, sign races, duration and decisions."""
import sys
import numpy as np
from sim import load, digest, supports, CONTRAST, WARM, LATE
from study import methods, jobs, CURVES, STAGE, SCREENS, LANDMARKS, mark
from geometry import quadrants, answer_quality, check, measures, mass, regions
from inference import means, ratio, fmt, draws, prediction, showrow


def idx(names,key):
    i=names.index(key)
    return slice(4*i,4*i+4)


def frame(t):
    return list(LANDMARKS).index(t)


def side(z,names,key,t):
    return supports(z['snaps'][:,frame(t),idx(names,key)])


def ys(z,names,t):
    p=supports(z['snaps'][:,frame(t),:-1])
    return (p==3).reshape(len(p),-1,4)@CONTRAST


def uncertainty(g):
    z=load('screen')
    if g in SCREENS:
        raw=mark(g,z)
        ids=np.flatnonzero(raw)
        print('screen counts',g,len(raw),len(ids),'incidence',len(ids)/len(raw),
              'positive,negative',(raw>0).sum(),(raw<0).sum())
        for h in (2048,3072):
            x=z['side'][:len(raw),[2048,3072].index(h),list(SCREENS).index(g)]
            v=(x==3)@CONTRAST
            print('t',h,'marked',len(ids),'same forecast',np.sum(v[ids]==raw[ids]))
        print('overlap of realized cohorts',
              [len(set(load('pred'+g)['seed'])&set(load('pred'+k)['seed'])) for k in 'NLV'])


def select(data,n):
    return {k:v[:n] for k,v in data.items()}


def exposure(g,z,names):
    print('Dose / path audit at 1536 and full horizon')
    q=z['cutinfo']
    c=z['cut']
    assert np.max(z['info'][:, :,4:])<1.e-10
    print('max per-step norm relative error, unmatched steps',np.max(z['info'][:,:,4:6],axis=(0,1)))
    print('distribution p10,50,90')
    for j,k in enumerate('NV'):
        eff=z['weighted'][:,j]**2/z['fourth'][:,j]
        showrow(k+' effective count',np.quantile(eff,[.1,.5,.9]))
        showrow(k+' per-matrix RMS',np.quantile(np.sqrt(z['power'][:,j]/1536),[.1,.5,.9]))
        showrow(k+' weighted pulse s',np.quantile(np.sqrt(z['weighted'][:,j]),[.1,.5,.9]))
    showrow('V/N added RMS',np.quantile(np.sqrt(z['power'][:,1]/z['power'][:,0]),[.1,.5,.9]))
    print('name mean per-matrix added power, dose/native RMS med, input / output > own gradient rate, path sum median, '
          'cut abs delta v/v med, pure square/v med, abs delta m med on assigned entries')
    for h,key in enumerate(names[:-1]):
        sl=slice(4*h,4*h+4)
        v=q[:,sl]
        act=[v[:,:,16:18].sum(2),v[:,:,22]]
        if not np.any(act[1]): continue
        assert np.all(act[1]>0)
        trajectory=z['info'][:,sl,3]
        show=[*v[:,:,16:18].mean((0,1)),np.median(np.sqrt(act[0]/act[1])),
              *(v[:,:,20:22].mean((0,1))/1536),np.median(trajectory)]
        if key in ('N','V','L','P24/1','P24/1536','N1','N1536','minN','ownV'):
            assigned=[(i,i//2) for i in range(4)]+[(i,8+i%2) for i in range(4)]
            b,d=zip(*assigned)
            word=c[:,sl,2][:,b,d]
            show += [np.median(abs(v[:,b,26+np.array(d)]/word)),np.median(v[:,b,36+np.array(d)]/word),
                     np.median(abs(v[:,b,46+np.array(d)]))]
        showrow(key,show)
        if key=='L': assert not np.any(v[:,:,20:22])
        if key in ['add','remove']:
            showrow('v correction cap rate',[v[:,:,23].sum()/v[:,:,24].sum(),v[:,:,25].mean()])
    if g=='U':
        print('energy corresponding pairs, max relative residual')
        for a,b,i in [('N','N1',18),('N','N256',18),('N','N1536',18),('N','Nu1',16),
                      ('P24/1','P24/1536',18),('P24/1','P24/u1536',16)]:
            err=abs(q[:,idx(names,a),i:i+2]/q[:,idx(names,b),i:i+2]-1)
            print(a,b,'age' if i==18 else 'raw',err.max())
            assert err.max()<1.e-10
    else:
        group=names[0]
        for name,other,cols in [('global',-1,[3]),('layer',-1,[0,1,2]),
                                 ('clock',slice(0,4),[3]),('layers',slice(0,4),[0,1,2])]:
            left=z['info'][:,idx(names,group+':::'+name),:][:,:,cols]
            right=z['info'][:,other,:] if other!=-1 else z['info'][:,[-1],:]
            err=abs(left-right[:,:,cols])/(left+1.e-15)
            print(name,'max cumulative relative discrepancy',err.max())
            assert err.max()<1.e-10
    if g=='N':
        for key in ['N:::s1536','N:::s-1536']:
            a=c[:,:4]
            b=c[:,idx(names,key)]
            np.testing.assert_array_equal(a[:,:,:2],b[:,:,:2])
            if key.endswith('-1536'):
                residual=a[:,:,2]-b[:,:,2]-q[:,:4,26:36]
                assert np.max(abs(residual))<1.e-11
                print('weight/m same, erase excess v max residual',np.max(abs(residual)))
            else:
                np.testing.assert_array_equal(a[:,:,2,:6],b[:,:,2,:6])
                print('at swap W,m and nonoutput v bitwise identical')


def timing(f,z,fn,zn,key):
    x=np.stack([d['early'][:,idx(names,key),0] for d,names in [(f,fn),(z,zn)]])
    nil=4097
    h=np.where(x==0,nil,x)
    errors=abs(h[0]-h[1])
    print('early sign crossing',key,'n',len(f['seed']),'censor 4097')
    means(**{k:errors[:,:,j].mean(1) for j,k in enumerate(['a0','a1','d0','d1'])})
    both=(h[0]<nil)&(h[1]<nil)
    print('crosses P,T,both,MAE when both',*[a.sum() for a in [h[0]<nil,h[1]<nil,both]],
          np.mean(errors[both]) if both.any() else np.nan)
    r=z['start']
    conflict=r[:,:2]*(r[:,8:]-r[:,6:8])>0
    for mode,arr in zip(['forecast','observed'],h):
        groups=[]
        for a in [0,1]:
            for b in [0,1]:
                for i in [0,1]:
                    q=conflict[:,i]
                    early=arr[q,2*a+b]
                    groups.append([a==i,b==i,len(early),np.sum(early[:,i]<early[:,2+i]),
                                   np.sum(early[:,i]>early[:,2+i]),np.sum(early[:,i]==early[:,2+i])])
        u=np.array(groups)
        print(mode,'a first,d first,tied times incl censored by receiving site')
        for aa,bb in [(1,1),(1,0),(0,1),(0,0)]:
            print(aa,bb,*u[(u[:,0]==aa)&(u[:,1]==bb),2:].sum(0))
    events=z['events'][:,idx(zn,key),2]
    A=events[:,:,:2].sum(2)
    X=z['snaps'][:,frame(WARM),idx(zn,key)]
    Y=supports(X)==3
    print('any input flip, repeated in a cell, any→sole, repeated→sole, Y no reversal',
          (A>0).sum(),(events[:,:,:2]>1).any(2).sum(),((A>0)&~Y).sum(),
          ((events[:,:,:2]>1).any(2)&~Y).sum(),(Y&(A==0)).sum())


def pscore(f,z,fn,zn,key,t,forecast=4096,marked=False):
    p=side(f,fn,key,forecast)
    a=side(z,zn,key,t)
    pred=(p==3)@CONTRAST
    real=(a==3)@CONTRAST
    print('test',key,'horizon',t,'n',len(real),'mean pred/observed',pred.mean(),real.mean())
    print('actual Δ counts −1,−.5,0,.5,1',np.bincount(2+(real*2).astype(int),minlength=5))
    print('Same Cross Y counts',np.sum(a[:,[0,3]]==3),np.sum(a[:,[1,2]]==3),
          'signed support counts 0,1,2,3',np.bincount(a.ravel(),minlength=4))
    means(net=real,accuracy_signed_side=(a==p).mean(1),changed=(real!=0),predicted=(pred!=0))
    prediction(real,pred)
    use=pred!=0
    if use.any():
        signed=real[use]*np.sign(pred[use])
        print('predicted marks',use.sum(),'actual follows/zero/opposes',
              (signed>0).sum(),(signed==0).sum(),(signed<0).sum())
        means(signed_marked=signed)
        for direction in [1,-1]:
            x=real[np.sign(pred)==direction]
            if len(x): means(**{f'raw when prediction {direction:+d} n={len(x)}':x})
    if marked:
        assert use.all()
        race=idx(fn,key+':race')
        sim=f['snaps'][:,-1,race,:2]
        simple=(sim.prod(2)<0)@CONTRAST
        means(MSE_race=(real-simple)**2,gain_vs_race=(real-simple)**2-(real-pred)**2)
        early=(side(f,fn,key,2048)==3)@CONTRAST
        means(MSE_2048=(real-early)**2,gain_vs_2048=(real-early)**2-(real-pred)**2)
    return np.sign(pred)


def decisions(f,z,fn,zn,key,t,sgn=None,lookup=None):
    w=z['snaps'][:,frame(t),idx(zn,key)]
    metrics,first,second=quadrants(w)
    print('decisions',key,'horizon',t,'n',len(w))
    print('Same,Cross mean correct strict,c0,c1,wrong strict,tie,acc0,acc1,useful')
    for group,k in [('same',[0,3]),('cross',[1,2])]:
        showrow(group,[m[:,k].mean() for m in metrics.values()])
    d={k:v@CONTRAST for k,v in metrics.items()}
    np.testing.assert_allclose(d['acc0'],first['fromStrict']+first['fromResolve']+first['fromCreate'],atol=1.e-13)
    means(**{'Δ'+k:v for k,v in d.items()})
    if sgn is not None:
        use=sgn!=0
        if use.any():
            print('signed gains n',use.sum())
            means(**{'signed '+k:(v*sgn)[use] for k,v in d.items()})
    print('held input site, Same vs Cross')
    means(**first)
    ratio('tie share among changed',first['changed0']-first['opposite'],first['changed0'])
    print('held readout site, Same vs Cross')
    means(**{k:second[k] for k in ('changed0','opposite','strictRepair','strictDamage')})
    ratio('tie share among changed',second['changed0']-second['opposite'],second['changed0'])
    if lookup is False: return
    x=f['snaps'][:,-1,idx(fn,lookup or key)]
    forecast=answer_quality(w,x,z['snaps'][:,frame(t),-1])
    for name,m in zip(['polar','template','native oracle'],forecast.transpose(1,2,0)):
        print('forecast',name)
        means(hard_agreement=m[0],threeway_agreement=m[1],actual_change=m[2],pred_change=m[3],
              strict_correct_error=m[7]-m[6])
        ratio('F1',2*m[4],m[2]+m[3])
        ratio('directed F1',2*m[5],m[2]+m[3])
    p=quadrants(x)[0]
    err={k:(p[k]-metrics[k])@CONTRAST for k in ['wrong','correct','tie','acc0','acc1']}
    print('polar predicted minus observed')
    means(**err,wrongMAE=abs(err['wrong']))


def controls(g,f,z,fn,zn,t):
    a=ys(z,zn,t)
    rows=ys(f,fn,4096)
    sign=np.sign(rows[:,0])
    assert np.all(sign!=0)
    b=sign[:,None]*a
    print('controls',g,t,'signed effects by frozen primary, n',len(b))
    means(**dict(zip(zn[:-1],b.T)))
    means(**{'full − '+key:b[:,0]-b[:,i] for i,key in enumerate(zn[:-1]) if i})
    means(**{'net '+key:a[:,i] for i,key in enumerate(zn[:-1])})
    if len(zn)>8:
        means(**{'square − first':b[:,zn.index(g+':square')]-b[:,zn.index(g+':first')]})
    if g=='N' and 'N:::s768' in zn:
        means(**{'swap1536 − swap768':b[:,zn.index('N:::s1536')]-b[:,zn.index('N:::s768')]})
    return sign


def population(f,z,fn,zn):
    print('UNSELECTED trajectories. Entries are means of Δ. Same column order for all rows.')
    print('names',*zn[:-1])
    for t in LANDMARKS[:-1]:
        showrow(str(t),ys(z,zn,t).mean(0))
        if t<=4096: showrow('polar',ys(f,fn,t).mean(0))
    a,p=[],[]
    for t in [1024,2048,4096,WARM]:
        y=ys(z,zn,t)
        v=ys(f,fn,min(t,4096))
        a.append(y[:,[zn.index(k) for k in CURVES]])
        p.append(v[:,[fn.index(k) for k in CURVES]])
        print('net curves t',t)
        means(**dict(zip(zn[:-1],y.T)))
        print('pooled curve forecast',*CURVES)
        prediction(a[-1],p[-1])
    a,p=np.stack(a,1),np.stack(p,1)
    print('net forecast absolute errors across starts by horizon and method',np.abs((a-p).mean(0)))
    def calibration(x):
        return [abs(x[:,:3].mean(0)).mean(),abs(x[:,3].mean(0)).mean()]
    x=a-p
    bs=draws(len(a))@x.reshape(len(a),-1)
    bs=np.abs(bs).reshape(-1,4,len(CURVES))
    for k,values,theta in zip(['early','warm'],[bs[:,:3].mean((1,2)),bs[:,3].mean(1)],calibration(x)):
        print('mean |net error|',k,fmt(np.r_[theta,np.quantile(values,[.025,.975])]))
    v=draws(len(a))@a[:,0]
    i,j=CURVES.index('N1'),CURVES.index('N1536')
    print('|N1|−|N1536| at 1024',fmt(np.r_[abs(a[:,0,i].mean())-abs(a[:,0,j].mean()),
                                        np.quantile(abs(v[:,i])-abs(v[:,j]),[.025,.975])]))
    long=load('longU')
    lm=methods('U','long')
    for key in ['N','L','V','P24/1','P24/1536']:
        early=(side(f,fn,key,4096)==3)@CONTRAST
        later=(supports(long['snaps'][:,-1,idx(lm,key)])==3)@CONTRAST
        actual=(side(z,zn,key,WARM)==3)@CONTRAST
        print('extrapolation',key,'forecast short/long, actual',early.mean(),later.mean(),actual.mean())
        means(short_MSE=(early-actual)**2,long_MSE=(later-actual)**2,
              short_gain=(later-actual)**2-(early-actual)**2)
    key='N'
    simple=(long['snaps'][:,2,idx(lm,'N:race'),:2].prod(2)<0)@CONTRAST
    v=(side(z,zn,key,WARM)==3)@CONTRAST
    p=(side(f,fn,key,4096)==3)@CONTRAST
    means(N_race_MSE=(simple-v)**2,N_gain_vs_race=(simple-v)**2-(p-v)**2)
    for name in ['N','L','V','N::1','P24/1','P24/1536']:
        y=side(z,zn,name,WARM)==3
        early=side(z,zn,name,4096)==3
        hit=(y[:,[0,3]]!=y[:,[1,2]]).mean(1)
        print('contrast heterogeneity',name,'early bilateral losses/gains',
              np.sum(early&~y),np.sum(~early&y))
        means(any_paired_Y_change=hit,net=y@CONTRAST,absolute=abs(y@CONTRAST))
    for key in ['N','V','L','P24/1','P24/1536']:
        timing(f,z,fn,zn,key)
        sign=pscore(f,z,fn,zn,key,WARM)
        decisions(f,z,fn,zn,key,WARM,sign)


def report(g,kind='train'):
    z=load(kind+g)
    n=len(z['seed'])
    print('RUN',kind,g,n,digest(z))
    f=select(load('pred'+g),n)
    fn=methods(g,'pred')
    zn=methods(g,kind)
    np.testing.assert_array_equal(z['seed'],f['seed'])
    np.testing.assert_array_equal(z['start'],f['start'])
    print('design',jobs(g,kind))
    if kind=='train':
        uncertainty(g)
        exposure(g,z,zn)
        if g=='U':
            population(f,z,fn,zn)
        else:
            timing(f,z,fn,zn,g)
            pscore(f,z,fn,zn,g,4096,marked=True)
            pscore(f,z,fn,zn,g,WARM,marked=True)
            sign=controls(g,f,z,fn,zn,WARM)
            for key in [g,g+':square',g+':first',g+'::1',g+':::layer',g+':::layers']:
                decisions(f,z,fn,zn,key,WARM,sign,None if key==g else False)
    else:
        original=select(load('train'+g),n)
        on=methods(g,'train')
        for key in (['N','V','L'] if g=='U' else [g]):
            old=side(original,on,key,WARM)
            y=side(z,zn,key,WARM)
            print('paired warm vs original',kind,key,n)
            means(side_agrees=(old==y).mean(1),change=((y==3)@CONTRAST)-((old==3)@CONTRAST))
            if kind=='stock':
                for t in (1024,4096,WARM):
                    a=side(original,on,key,t)
                    b=side(z,zn,key,t)
                    print('stock side differences',key,t,(a!=b).sum(),a.size)
            else:
                sign=pscore(f,z,fn,zn,key,WARM)
                pscore(f,z,fn,zn,key,LATE)
                late=side(z,zn,key,LATE)
                print('bilateral lost/gained at 32768',((y==3)&(late!=3)).sum(),((y!=3)&(late==3)).sum())
                decisions(f,z,fn,zn,key,LATE,sign,False)
        if g!='U' and kind=='rep':
            controls(g,f,z,fn,zn,WARM)
            controls(g,f,z,fn,zn,LATE)


if __name__=='__main__':
    for tag in sys.argv[1:]:
        report(tag[-1],tag[:-1])
