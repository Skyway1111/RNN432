"""Registered pointwise tests and head-to-head controls on whole paired learners."""
import argparse
from collections import Counter

import numpy as np

from common import (ARMS, BIAS, CACHE, CHECK, HERE, NAMES, SIG, canon, decode,
                    geometry, width)
from forecast import CROSS, MODES, ORDINARY

IX=NAMES.index
I=lambda a:np.array([IX(n) for n in a])
INF=np.inf


def per(x):
    return np.reshape(x,(len(x),-1)).mean(1)


def loss(err,base):
    return np.sum(err**2)/np.sum(base**2)


def corr(x,y):
    return np.corrcoef(x.ravel(),y.ravel())[0,1]


def sign(x,y):
    return (np.sign(x)==np.sign(y)).mean()


class Tests:
    def __init__(self,n):
        self.n=n
        self.names=[]
        self.bounds=[]
        self.columns=[]

    def add(self,name,num,den=None,lo=-INF,hi=INF):
        self.names.append(name)
        self.bounds.append((lo,hi))
        self.columns.extend([per(num),np.ones(self.n) if den is None else per(den)])

    def mse(self,name,err,base,hi):
        self.add(name,err**2,base**2,hi=hi)

    def report(self,held):
        n=self.n
        keys=2261000 if held else 2279600
        draws=np.random.default_rng(keys).integers(n,size=(20000,n))
        weights=np.array([np.bincount(row,minlength=n) for row in draws],float)
        vals=np.column_stack(self.columns)
        sums=np.vstack([vals.sum(0),weights@vals])
        ratio=sums[:,::2]/sums[:,1::2]
        ci=np.quantile(ratio[1:],[.025,.975],axis=0)
        print('Whole-start percentile paired bootstrap 20000 PCG64',keys,'strict 95% pointwise')
        print('test estimate lower upper thresholds result')
        passed=Counter()
        total=Counter()
        for name,p,(a,b),(lo,hi) in zip(self.names,ratio[0],ci.T,self.bounds):
            tested=(lo,hi)!=(-INF,INF)
            ok=a>lo and b<hi
            if tested:
                passed[name[:2]]+=int(ok)
                total[name[:2]]+=1
            mark=('PASS' if ok else 'MISS') if tested else '-'
            print(f'{name:39s} {p:.10g} {a:.10g} {b:.10g} ({lo},{hi}) {mark}')
        print('pointwise count',' '.join(f'{k}={passed[k]}/{v}' for k,v in total.items()),
              'all',sum(passed.values()),'/',sum(total.values()))


class Sample:
    def __init__(self,folder):
        cp=np.load(folder/'cut.npz')
        self.pred=dict(np.load(folder/'forecast.npz'))
        self.burst=dict(np.load(folder/'bursts.npz'))
        self.future=dict(np.load(folder/'future.npz'))
        self.all=cp['state']
        self.ok=cp['ok']
        self.seed=cp['seeds'][self.ok]
        self.n=len(self.seed)
        for a in (self.pred,self.future,self.burst):
            np.testing.assert_array_equal(self.seed,a['seeds'])
        assert list(self.pred['full_arms'])==list(self.future['arms'])==NAMES
        assert np.array_equal(self.future['check'],CHECK)
        self.start=self.all[self.ok]
        self.x=canon(self.start[:,0])
        self.state=self.future['state'].swapaxes(1,2)
        self.obs=self.state[:,:,:,0]
        self.est=self.pred['full_weights']
        self.y=canon(self.obs)
        self.h=canon(self.est)
        self.dW=self.obs[:,:,-1]-self.start[:,None,0]
        self.pW=self.est[:,:,-1]-self.start[:,None,0]
        self.dw=width(self.y[:,:,-1])-width(self.x[:,None])
        self.pw=width(self.h[:,:,-1])-width(self.x[:,None])
        self.dS=geometry(self.y[:,:,-1])[0][...,0]-geometry(self.x)[0]
        self.pS=geometry(self.h[:,:,-1])[0][...,0]-geometry(self.x)[0]
        raw=self.future['sums'][:,-1]
        assert np.all(raw[:,:,17]==2048)
        self.table=t=raw/2048
        self.err=t[:,:,0]
        self.mean=t[:,:,2:4]
        self.var=t[:,:,4:6]-self.mean**2
        self.cross=(t[:,:,6]-self.mean.prod(-1))/np.sqrt(self.var.prod(-1))
        first=geometry(self.y[:,:,-2])[1]-SIG
        last=geometry(self.y[:,:,-1])[1]-SIG
        prev=self.mean+(first-last)/2048
        prior=t[:,:,4:6]+(first**2-last**2)/2048-prev**2
        self.lag=(t[:,:,7:9]-self.mean*prev)/np.sqrt(self.var*prior)
        self.pm=a=self.pred['full_model'][:,:,-1]
        self.pvar=a[:,:,3:5]
        self.plag=np.divide(a[:,:,6:8],self.pvar,out=np.zeros_like(self.pvar),where=self.pvar>0)
        self.pcross=np.divide(a[:,:,5],np.sqrt(np.maximum(self.pvar.prod(-1),0)),
                              out=np.zeros_like(self.cross),where=self.pvar.prod(-1)>0)

    def tests(self):
        T=Tests(self.n)
        E=lambda n:self.err[:,IX(n)]
        w=lambda n:self.dw[:,IX(n)]
        s=lambda n:self.dS[:,IX(n)]
        T.add('P1 error D/N',E('D'),E('N'),.002,.025)
        T.add('P1 error V/N',E('V'),E('N'),1.04)
        T.add('P1 width D-N',w('D')-w('N'),lo=.045)
        T.add('P1 width V-N',w('V')-w('N'),hi=-.01)
        T.add('P1 S D-N',s('D')-s('N'),lo=0)
        T.add('P1 error W/U',E('W'),E('U'),hi=.15)
        T.add('P1 width W-U',w('W')-w('U'),lo=.02)
        T.add('P1 error U/N',E('U'),E('N'),.52,.90)
        for n in ('F','L'):
            T.add('P1 error '+n+'D/'+n,E(n+'D'),E(n),hi=.06)
        dw,pw,dW,pW=self.dw,self.pw,self.dW,self.pW
        for n in ORDINARY:
            i=IX(n)
            T.add('P2 predicted/actual error '+n,self.pm[:,i,0],E(n),.75,1.30)
            T.add('P2 predicted/actual variance '+n,self.pvar[:,i],self.var[:,i],.60,1.50)
            T.add('P2 lag1 forecast minus actual '+n,self.plag[:,i]-self.lag[:,i],lo=-.15,hi=.15)
            T.mse('P2 ten-W '+n,pW[:,i]-dW[:,i],dW[:,i],.045)
            T.mse('P2 recurrent '+n,pW[:,i,2:6]-dW[:,i,2:6],dW[:,i,2:6],.13)
            T.mse('P2 width '+n,pw[:,i]-dw[:,i],dw[:,i],.12)
        T.add('P2 lag1 L-F',self.lag[:,IX('L')]-self.lag[:,IX('F')],lo=.15)
        T.add('P2 error F/L',E('F'),E('L'),.9,1.7)
        group=I(ORDINARY[1:])
        def contrast(y,p,g,j):
            a=y[:,g]-y[:,j:j+1]
            return p[:,g]-p[:,j:j+1]-a,a
        T.mse('P2 beta contrasts ten-W',*contrast(dW,pW,group,IX('N')),.55)
        T.mse('P2 beta contrasts width',*contrast(dw,pw,group,IX('N')),.60)
        group=I(ORDINARY)
        for key,bnd in [('flat',.60),('nofeedback',.80)]:
            a=width(canon(self.pred[key+'_weights'][:,:len(group),-1]))
            T.mse('P2 width MSE vs '+key,pw[:,group]-dw[:,group],
                  a-width(self.y[:,group,-1]),bnd)
        T.add('P3 sign correlation M',self.cross[:,IX('M')],hi=-.55)
        T.add('P3 sign correlation P',self.cross[:,IX('P')],lo=.55)
        T.add('P3 error P/M',E('P'),E('M'),1.05)
        T.add('P3 S P-M',s('P')-s('M'),hi=0)
        T.mse('P3 P-M contrasts ten-W',*contrast(dW,pW,I(['P']),IX('M')),.60)
        T.mse('P3 P-M contrasts width',*contrast(dw,pw,I(['P']),IX('M')),.65)
        for n in CROSS[:4]:
            i=IX(n)
            T.add('P3 predicted/actual error '+n,self.pm[:,i,0],E(n),.70,1.40)
            T.add('P3 predicted/actual variance '+n,self.pvar[:,i],self.var[:,i],.55,1.60)
        T.add('P4 error C0/W',E('C0'),E('W'),hi=.25)
        T.add('P4 error C2/W',E('C2'),E('W'),2.)
        T.add('P4 error Clin/W',E('Clin'),E('W'),hi=.35)
        T.add('P4 error FW/LW',E('FW'),E('LW'),3.)
        i=IX('W')
        T.add('P4 W share |c-s| above .001',self.table[:,i,19],self.table[:,i,20],.40)
        T.add('P4 W rate above .001',self.table[:,i,18]/2,hi=.15)
        T.add('P4 D variance forecast/actual',self.pvar[:,IX('D')],self.var[:,IX('D')],.7,1.4)
        T.add('P4 W Gaussian error/actual',self.pm[:,i,0],E('W'),2.)
        for j,n in enumerate(self.burst['arms'][:4]):
            T.add('P4 Poisson error/actual '+n,self.burst['stats'][:,j,0,0],E(n),.65,1.4)
        T.add('P5 error Db/D',E('Db'),E('D'),hi=.12)
        T.add('P5 error Da/D',E('Da'),E('D'),1.7,2.3)
        T.add('P5 error Db/Ds',E('Db'),E('Ds'),hi=.65)
        T.add('P5 error Db/Dt',E('Db'),E('Dt'),hi=.9)
        i=IX('D')
        T.mse('P5 signed D bias',self.pm[:,i,1:3]-self.mean[:,i],self.mean[:,i],.005)
        T.add('P5 D between-block variance share',self.future['blocks'][:,:,0].var(1),self.var[:,i],.70)
        T.add('P5 width Db-D',w('Db')-w('D'),lo=-.003,hi=.003)
        # All remaining intervals are descriptive.
        for n in ['D','Db','W','Whalf','C0','Clin','M','P','MPair','PPair']:
            T.add('observed N/'+n,E('N'),E(n))
        for a,b in [('P','M'),('PPair','MPair'),('FP','FM'),('LP','LM'),('Db','Da'),('C0','C2'),('W','Cneg')]:
            T.add('observed width '+a+'-'+b,w(a)-w(b))
            T.add('observed S '+a+'-'+b,s(a)-s(b))
            T.add('observed error '+a+'/'+b,E(a),E(b))
        T.add('observed N mean error',E('N'))
        T.add('observed D mean error',E('D'))
        T.add('observed Db mean error',E('Db'))
        T.add('D predicted stationary / observed var',self.pm[:,i,12:14],self.var[:,i])
        T.add('D predicted stationary / within-bin',self.pm[:,i,12:14],self.var[:,i]-self.future['blocks'][:,:,0].var(1))
        return T

    def describe(self):
        raw=self.future['sums']
        a=self.all[:,0,:2]
        d=self.all[:,0,8:]-self.all[:,0,6:8]
        opposite=(a.prod(-1)<0)
        oriented=opposite&((a*d<0).all(1))
        print('512 starts' if len(a)==512 else 'development starts',len(a),'opposite',opposite.sum(),
              'oriented',oriented.sum(),'eligible',self.n,'all retained',len(self.seed))
        print('cuts',self.seed[0],self.seed[-1],'order counts',np.bincount((self.start[:,0,0]>0).astype(int)))
        print('steps',raw[:,:,:,17].sum(),'tie steps mass',raw[:,:,:,1].sum(),
              'orientation loss, missed gates and intervention disabled',raw[:,:,:,14:17].sum((0,1,2)))
        print('forecast flags',self.pred['full_failed'][:,:,-1].sum(0))
        print('arm   err  predicted  var(c)  predicted  sign-cor  predicted  lag1  predicted  lag2  predicted',
              'mean-c+ mean-c- pred+ pred- stationary-var%  tail(.001)  share  gate misses')
        for i,n in enumerate(NAMES):
            p=self.pm[:,i]
            a=self.table[:,i]
            row=[self.err[:,i],p[:,0],self.var[:,i],self.pvar[:,i],self.cross[:,i],self.pcross[:,i],
                 self.lag[:,i],self.plag[:,i],(a[:,9:11]-self.mean[:,i]**2)/self.var[:,i],
                 p[:,8:10]/p[:,3:5],*self.mean[:,i].T,*p[:,1:3].T,
                 100*p[:,12:14].mean()/self.pvar[:,i].mean(),a[:,18]/2,a[:,19].sum()/a[:,20].sum(),a[:,15]]
            print(f'{n:6}',*['%.8g'%np.mean(t) for t in row])
        x0=self.x[:,None]
        S,c,l,h,L=geometry(x0)
        y=self.y[:,:,-1]
        x=self.h[:,:,-1]
        A=geometry(y)[-1]-L
        Ap=geometry(x)[-1]-L
        v=decode(self.state[:,:,-1])[2]
        print('arm  ΔS pred  Δwidth pred  Δlambda pred   W-MSE/R/input/output/width/S/lambda',
              'signW signR |log-v| ΔW-L2   norm-gm² norm-gv² norm-update²  max stability fraction, fixed-point residual')
        for i,n in enumerate(NAMES):
            a=self.table[:,i]
            d,f=self.dW[:,i],self.pW[:,i]
            metrics=[self.dS[:,i],self.pS[:,i],self.dw[:,i],self.pw[:,i],A[:,i],Ap[:,i]]
            metrics+=[loss((f-d)[:,s],d[:,s]) for s in [slice(None),slice(2,6),slice(None,2),slice(6,None)]]
            metrics+=[loss((u-w)[:,i],w[:,i]) for u,w in [(self.pw,self.dw),(self.pS,self.dS),(Ap,A)]]
            metrics+=[sign(f,d),sign(f[:,2:6],d[:,2:6]),
                      abs(np.log(self.pred['full_v'][:,i,-1]/v[:,i])),np.linalg.norm(d,axis=1),*a[:,11:14].T,
                      self.pred['full_stiff'][:,i,-1].max(),self.pred['full_residual'][:,i,-1].max()]
            print(f'{n:6}',*['%.8g'%np.mean(t) for t in metrics])
        misses=self.burst.get('nonfinite',np.empty((0,4),int))
        print('Poisson nonfinite path count',len(misses),'out of',self.n*int(self.burst['rep'])*self.burst['controls'].sum())
        for row,j,r,k in misses[:100]:
            print('Poisson cut fallback learner/arm/replicate/control',self.seed[row],self.burst['arms'][j],r,k)
        if len(misses):
            for j,n in enumerate(self.burst['arms']):
                count=self.burst['valid_count'][:,j].sum(0)
                finite=self.burst['valid_error'][:,j].sum(0)/count
                print('Poisson finite-only error',n,finite[:self.burst['controls'][j]])
        print('Decision forecast components by late-window error. Poisson law controls use the same marks.')
        print('name mode  error  estimate/observed  estimate-MC-SE  estimate/observed variance  tail rate  tail share  rate(|nu|>.25)')
        for j,n in enumerate(self.burst['arms']):
            i=IX(n)
            mu=self.burst['stats'][:,j].mean(0)
            se=np.linalg.norm(self.burst['mc'][:,j,:,0],axis=0)/self.n
            for k in range(int(self.burst['controls'][j])):
                r=mu[k]
                print(n,['Poisson','fixed-v','additive'][k],*['%.8g'%z for z in [
                     r[0],r[0]/self.err[:,i].mean(),se[k],r[3:5].mean()/self.var[:,i].mean(),
                     r[5]/2,r[6]/r[7],r[9]/2]])
        print('Each endpoint. W, width MSE vs movement, S and slope-restricted lambda mean displacement observed/predicted')
        for group in [ORDINARY,CROSS[:4],['D'],['Db'],['W','Whalf','FW','LW']]:
            idx=I(group)
            for j,t in enumerate(CHECK):
                m=self.obs[:,idx,j]
                obs=m-self.start[:,None,0]
                u=self.est[:,idx,j]
                true,guess=self.y[:,idx,j],self.h[:,idx,j]
                cols=[loss(m-u,obs),loss(width(true)-width(guess),width(true)-width(x0)),
                      (geometry(true)[0]-S).mean(),(geometry(guess)[0]-S).mean(),
                      (geometry(true)[-1]-L).mean(),(geometry(guess)[-1]-L).mean()]
                print('+'.join(group),int(t),*['%.8g'%v for v in cols])
        print('D and Db between- and within-64 update variance, modeled slow and fast variance')
        for j,name in enumerate(['D','Db']):
            i=IX(name)
            between=self.future['blocks'][:,:,j].var(1).mean()
            fast=self.pm[:,i,12:14].mean()
            print(name,between,self.var[:,i].mean()-between,self.pvar[:,i].mean()-fast,fast)
        print('Threshold tests are conditional on signs and overlap at the cut. No forecast for excluded starts.')

    def controls(self):
        x,m,v,_,perm=decode(self.start)
        z=x[:,None]
        S,c,lo,hi,L=geometry(x)
        features=np.column_stack([x,m/np.sqrt(v),np.log(v),S,c,lo,hi,L,1/L,1/x[:,:4],
                                  np.log(x[:,:4]),x[:,:2]*x[:,2:4]])
        y=self.dW
        yw=self.dw
        y_aligned=np.take_along_axis(y,perm[:,None],axis=-1)
        aligned=np.concatenate([y_aligned,yw],-1)
        means=(aligned.sum(0)-aligned)/(self.n-1)
        ridge=np.zeros_like(aligned)
        for parity in (0,1):
            test=self.seed%2==parity
            train=~test
            a=(features-features[train].mean(0))/np.maximum(1.e-14,features[train].std(0))
            b=aligned[train].reshape(train.sum(),-1)
            b0=b.mean(0)
            coef=np.linalg.solve(a[train].T@a[train]+np.eye(a.shape[1]),a[train].T@(b-b0))
            ridge[test]=(a[test]@coef+b0).reshape(test.sum(),len(NAMES),-1)
        def raw(a):
            return np.take_along_axis(a[:,:,:10],perm[:,None],axis=-1),a[:,:,10:]
        predictions={'law':(self.pW,self.pw),'meanLOO':raw(means),'parityRidge':raw(ridge),
                     'first64':((self.est[:,:,0]-self.start[:,None,0])*64,(width(self.h[:,:,0])-width(z))*64)}
        for key in MODES:
            if key=='full':
                continue
            p=self.pred[key+'_weights'][:,:,-1]
            out=np.full_like(y,np.nan)
            out[:,I(MODES[key])]=p
            predictions[key]=(out-self.start[:,None,0],width(canon(out))-width(z))
        print('Controls. MSE/actual change, W then width. MeanLOO and ridge use other held outcomes.')
        for group in (ORDINARY,CROSS[:4],['D','V'],['W','FW','LW','Whalf']):
            g=I(group)
            for k,(a,b) in predictions.items():
                if not np.isfinite(a[:,g]).all():
                    continue
                print('+'.join(group),k,loss(a[:,g]-y[:,g],y[:,g]),loss(b[:,g]-yw[:,g],yw[:,g]))
        print('Contrasts. MSE/observed, corr and signs over ten raw W and two widths, recurrent-only MSE/sign.')
        print('oracle-time uses best scalar multiple of observed reference displacement for each learner and metric.')
        for names,base in [(ORDINARY[1:],'N'),(['F'],'N'),(['L'],'N'),(['Q'],'N'),(['H'],'N'),
                           (['P'],'M'),(['PPair'],'MPair'),(['FP'],'FM'),(['LP'],'LM'),
                           (['D'],'N'),(['V'],'N'),(['W'],'U'),(['Db'],'Da'),(['C2'],'C0')]:
            i,j=I(names),IX(base)
            contrast=lambda a:a[:,i]-a[:,j:j+1]
            truth,wt=contrast(y),contrast(yw)
            def oracle(delta,ordinary):
                coeff=(delta*ordinary).sum(-1,keepdims=True)/(ordinary*ordinary).sum(-1,keepdims=True)
                return coeff*ordinary
            ctrls={k:(contrast(a),contrast(b)) for k,(a,b) in predictions.items()}
            ctrls['oracle-time']=oracle(truth,y[:,j:j+1]),oracle(wt,yw[:,j:j+1])
            for k,(a,b) in ctrls.items():
                if not np.isfinite(a).all(): continue
                vals=[v for u,r in [(a,truth),(b,wt)] for v in
                      [loss(u-r,r),corr(u,r) if np.any(u) else np.nan,sign(u,r)]]
                vals.extend([loss((a-truth)[:,:,2:6],truth[:,:,2:6]),sign(a[:,:,2:6],truth[:,:,2:6])])
                print('+'.join(names)+'-'+base,k,*['%.8g'%v for v in vals])
            print('  Δθ mean cut-aligned p,q,e,f,Rpp,Rpn,Rnp,Rnn')
            for label,data in [('outcome',self.y[:,:,-1]),('law',self.h[:,:,-1])]:
                print(' ',label,*['%.8g'%v for v in contrast(data).mean((0,1))])
        print('Raw EMA attenuation predicts F/L',np.sqrt((.3/1.7)/(.01/1.99)),
              'for error vs realized',self.err[:,IX('F')].mean()/self.err[:,IX('L')].mean())
        for i in I(['N','D','M','P','W','Db','C2']):
            signloss=~(self.y[:,i,-1,:4]>0).all(1)
            hardest=np.argsort(self.err[:,i])[-3:][::-1]
            print('largest errors',NAMES[i],self.seed[hardest],self.err[hardest,i],'lost',signloss.sum())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--held',action='store_true')
    args=parser.parse_args()
    sample=Sample(HERE if args.held else CACHE)
    sample.tests().report(args.held)
    sample.describe()
    sample.controls()
