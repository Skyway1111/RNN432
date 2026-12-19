"""Paired, conditional bootstrap and the preregistered reversal tests."""
import sys

import numpy as np
from scipy.stats import rankdata

from forecast import ARMS,HORIZONS
from pack import gather,load
from score import FIELDS,SAVED
from spec import BASE,END,INDEX,NORMS,RATES,SHORT,TEST

def rho(x,y):
    def standard(v):
        r = rankdata(v,axis=-1)
        r -= r.mean(-1,keepdims=True)
        return r/np.maximum(1e-30,np.linalg.norm(r,axis=-1,keepdims=True))
    return (standard(x)*standard(y)).sum(-1)


def inversions(name,x,y):
    i,j = np.triu_indices(len(x),1)
    order = (x[i]-x[j])*(y[i]-y[j])
    movement = abs(rankdata(x)-rankdata(y))
    print('R10 order',name,'flips, ties in either, pairs, mean absolute rank change',
          (order<0).sum(),(order==0).sum(),len(order),round(movement.mean(),5))


class Results:
    def __init__(self,data):
        self.z = data
        self.s = data['score'].mean(1)
        self.n = len(data['seeds'])
        self.draws = np.random.default_rng(TEST+4).integers(self.n,size=(20000,self.n))
        ids = self.draws+self.n*np.arange(len(self.draws))[:,None]
        self.counts = np.bincount(ids.ravel(),minlength=ids.size).reshape(ids.shape)/self.n

    def value(self,arm,t,field='R10'):
        return self.s[:,SAVED.index((arm,t)),FIELDS.index(field)]

    def log(self,arm,t,field):
        return self.z['log'][:,INDEX[arm,t],NORMS.index(field)]

    def delta(self,a,b,t,field='R10'):
        return self.value(a,t,field)-self.value(b,t,field)

    def emit(self,name,mu,boot,op='',threshold=0,suffix=''):
        lo,hi = np.quantile(boot,[.025,.975])
        if op:
            def passes(x,y):
                return {'>':x>threshold,'<':y<threshold,'abs<':max(abs(x),abs(y))<threshold}[op]
            status = 'PASS' if passes(lo,hi) else 'UNCERTAIN' if passes(mu,mu) else 'MISS'
            suffix += f' {status} {op}{threshold:g}'
        print(f'{name:39} {mu: .8g} [{lo: .8g},{hi: .8g}]'+suffix)

    def show(self,name,values,op='',threshold=0):
        self.emit(name,values.mean(),self.counts@values,op,threshold,
                  f' +{(values>0).sum()}/{len(values)}')

    def mse_ratio(self,name,y,pred,baseline):
        a,b = (pred-y)**2,(baseline-y)**2
        denom = self.counts@b
        assert np.all(denom>0)
        self.emit('MSE ratio '+name,a.sum()/b.sum(),(self.counts@a)/denom)

    def rank(self,name,x,y,op='',threshold=0):
        boot = rho(x[self.draws],y[self.draws])
        self.emit(name,rho(x,y),boot,op,threshold)
        return rho(x,y),boot

    def test(self,a,b,t,field='R10',op='',threshold=0):
        self.show(f'{t} {a}-{b} {field}',self.delta(a,b,t,field),op,threshold)

    def predictions(self,include_ranks=True):
        print('P1 immediate signed contrast')
        for a,b in [('MC','AC'),('mC','AC'),('MC','BC')]:
            self.test(a,b,1,'Dloss','>')
        effect = (self.delta('AC','VC',64,'Dloss')+self.delta('MC','BC',64,'Dloss'))/2
        self.show('64 C minus v transplant, avg over m',effect,'>')
        for a in ['AE','ME','VE','BE','FE','ZE','RE']:
            np.testing.assert_array_equal(self.value(a,1,'Dloss'),self.value('T',0,'Dloss'))
        print('E first response exactly zero for retained, transplants, resets, fresh T')
        truth,pred,scalar = self.forecast('M',1)
        self.show('1 M forecast SE gain vs zero',truth**2-(truth-pred)**2,'>')
        self.show('1 M forecast SE gain vs length',(truth-scalar)**2-(truth-pred)**2,'>')
        for t in HORIZONS:
            y,p,s = self.forecast('M',t)
            self.mse_ratio(f'+{t} M vs zero',y,p,0.)
            self.mse_ratio(f'+{t} M vs measured length',y,p,s)

        print('P2 schedule, memory and comparison behavior')
        self.test('AC','AE',SHORT,'R10','>',.025)
        for s in 'CE':
            for a in 'MVB':
                self.test(a+s,'A'+s,SHORT,'R10','abs<',.025)
            if include_ranks:
                x,y,u = [self.value(a+s,SHORT) for a in 'ABU']
                self.rank(f'4096 {s} A,B rho',x,y,'>',.8)
                self.show(f'4096 {s} |B-A| minus |U-A|',abs(x-y)-abs(x-u),'<',.01)
        for field,op,k in [('R10','>',.05),('H','>',.10),('old2H','<',-.10),('G','>',.06),
                           ('L','abs<',.04),('middle','abs<',.04)]:
            self.test('AC','KC',SHORT,field,op,k)
        d10,d9 = [self.delta('AC','KC',SHORT,f) for f in ('R10','R9')]
        self.show('4096 AC-KC R10 minus R9',d10-d9,'>')
        self.show('4096 AC-KC R10 plus R9',d10+d9,'>')
        self.test('AW','AE',SHORT,'R10','abs<',.025)

        print('P3 weight transfer at matched clock, exposure, schedule and batches')
        for field,k in [('R10',.025),('L',.15),('R9',.20)]:
            self.test('FE','IE',SHORT,field,'>',k)
        self.test('FE','iE',SHORT,'R10','>')
        self.test('FE','IE',BASE,'R10','<',-.04)
        self.test('FE','IE',BASE,'H','<',-.05)
        self.test('AC','NC',BASE,'R10','<',-.10)
        self.test('AE','IE',BASE,'R10','<',-.04)
        self.test('AD','AE',BASE,'R10','abs<',.07)
        self.test('FE','AE',BASE,'R10','abs<',.07)
        self.test('FE','IE',BASE,'L','abs<',.05)

    def forecast(self,arm,t):
        j = HORIZONS.index(t)
        pred = self.z['pred'][:,ARMS.index(arm),j]-self.z['pred'][:,ARMS.index('A'),j]
        truth = self.delta(arm+'C','AC',t,'Dloss')
        reference = self.value('AC',t,'Dloss')-self.value('T',0,'Dloss')
        scalar = reference*(self.log(arm+'C',t,'path')/self.log('AC',t,'path')-1)
        return truth,pred,scalar

    def late(self):
        print('Matched 65536 natural updates, held-out ancillary rank tests')
        for field in ('R10','H','L','middle','acc','rank1','rank3'):
            fe,ie,ae,ad,ac = [self.value(a,BASE,field) for a in ('FE','IE','AE','AD','AC')]
            n = self.value('N',0,field)
            changed = abs(fe-ie)
            for name,u,v in [('weights',fe,ie),('optimizer',fe,ae),('shape',ad,ae),('C vs E',ac,ae),('data',n,ie)]:
                self.show(field+' signed '+name,u-v)
                self.show(field+' absolute '+name,abs(u-v))
                if field=='R10':
                    inversions('held out +65536 '+name,u,v)
            for name,u,v,threshold in [('optimizer',fe,ae,.08),('shape',ad,ae,.07),('data',n,ie,0)]:
                test = ('>',threshold) if field=='R10' and threshold else ()
                self.show(field+' weights distance minus '+name,changed-abs(u-v),*test)
            if field=='R10':
                m,a = self.rank('FE,AE rho',fe,ae,'>',.8)
                w,b = self.rank('FE,IE rho',fe,ie)
                self.emit('rho gap optimizer minus weights',m-w,a-b,'>',.35)
                self.rank('AE,AD rho',ae,ad)
                self.rank('N0,IE rho',n,ie)
                self.rank('AC,AE rho',ac,ae)
        for a in ('AC','AD','FE','IE','NC'):
            self.show('different choices vs AE '+a,1-self.value(a,BASE,'sameE'))

    def histories(self):
        z = self.z
        src = z['src'].astype(float)
        tm,tv,gm,gv = src[:,1:5].transpose(1,0,2)
        d,g,q = z['forces'].transpose(1,0,2)
        dot = lambda a,b: (a*b).sum(1)
        norm = lambda a: np.linalg.norm(a,axis=1)
        cos = lambda a,b: dot(a,b)/np.maximum(norm(a)*norm(b),1e-30)
        print('Exponential coefficients under identical future gradients, no claim that future gradients match.')
        print('schedule steps sumLR sumLR2 b1^steps b2^steps sumLRxb1^j sumLRxb2^j')
        for schedule,seq in RATES.items():
            for t in (64,SHORT,8192,BASE):
                if t<=len(seq):
                    eta = seq[:t].astype(float)
                    k = np.arange(1,t+1)
                    print(schedule,t,eta.sum(),eta@eta,.9**t,.999**t,eta@(.9**k),eta@(.999**k))
        print('Switch geometry, m and v from T or hard shadow G')
        for name,row in [('norm mT',norm(tm)),('norm mG',norm(gm)),('norm mG-mT',norm(gm-tm)),
                         ('cos(mT,mG)',cos(tm,gm)),('cos(mT-mG,d)',cos(tm-gm,d)),
                         ('cos(mT-mG,-g)',cos(tm-gm,-g)),('cos(d,-g)',cos(d,-g)),
                         ('sqrt total vG/vT',np.sqrt(gv.sum(1)/tv.sum(1))),
                         ('fraction vG>vT',(gv>tv).mean(1)),('sum d^2 /sqrt(vT)',(d*d/(np.sqrt(tv)+1e-8)).sum(1)),
                         ('sum d^2 /sqrt(vG)',(d*d/(np.sqrt(gv)+1e-8)).sum(1))]:
            self.show(name,row)
        print('Forecast C minus AC. SE gains positive favor gradient prediction. Path-length baseline scales AC response.')
        print('arm t true pred scalar RMSE_zero RMSE_pred RMSE_length sign_agreement rho delta_weight_cos sign_weight')
        for arm in 'MVBmvbZR':
            for t in HORIZONS:
                y,p,s = self.forecast(arm,t)
                rmse = lambda a: np.sqrt(np.mean((y-a)**2))
                dx = z['w'][:,INDEX[arm+'C',t]].astype(float)-z['w'][:,INDEX['AC',t]]
                j = HORIZONS.index(t)
                f = z['dx'][:,ARMS.index(arm),j]-z['dx'][:,0,j]
                values = (y.mean(),p.mean(),s.mean(),rmse(0),rmse(p),rmse(s),np.mean(y*p>0),
                          rho(y,p),cos(dx,f).mean(),np.mean(np.sign(dx)==np.sign(f)))
                print(arm,t,*[f'{v:.8g}' for v in values])
        print('Exploratory rank forecasts for R10. From T weights except where noted.')
        estimates = {'hard diagonal':dot(d,-g/(np.sqrt(q)+1e-8)), 'gradient':dot(d,-g),
                     'inherited v':dot(d,-g/(np.sqrt(tv)+1e-8)),'d squared':dot(d,d),
                     'forecast A step':z['pred'][:,0,0],
                     **{k:self.value('T',0,k) for k in ('R10','H','L','G','Dloss')},
                     'projected CE':self.value('T',0,'ce')+self.value('T',0,'Dloss')}
        for arm in ('AC','FE'):
            for t in (SHORT,BASE):
                outcome = self.value(arm,t)
                for name,x in estimates.items():
                    label = f'{t} {arm} rho {name}'
                    if name in ('hard diagonal','gradient','inherited v') and t==SHORT:
                        est,b = self.rank(label,x,outcome,'>' if name=='hard diagonal' else '',.25)
                        if name=='hard diagonal':
                            ref,ref_boot = est,b
                        else:
                            self.emit(f'{arm} hard diagonal minus {name}',ref-est,ref_boot-b,'>')
                    else:
                        print(label,f'{rho(x,outcome):.7f}')

    def tables(self):
        print('Arm means. Dloss is population contrast, estimated by conditional integration. Other columns see score.py.')
        print('arm t',*FIELDS)
        for j,(arm,t) in enumerate(SAVED):
            if t>=SHORT or arm in ('AC','AE','MC','VC','BC','FE','IE','KC','T','N','I'):
                print(arm,t,*[f'{x:.7f}' for x in self.s[:,j].mean(0)])
        print('Trajectory diagnostics incl max observed pre-update |logit| at checkpoints, not all intermediate values')
        print('arm t',' '.join(NORMS),'worst_step_abs worst_step_rel peak_max')
        for arm,end in END.items():
            logs = self.z['log'][:,INDEX[arm,end]]
            mask = np.array([a==arm for a,_ in INDEX])
            peak = self.z['log'][:,mask,-1].max()
            print(arm,end,*[f'{x:.7g}' for x in (*logs.mean(0),logs[:,5].max(),logs[:,6].max(),peak)])
            if arm[0].islower():
                ref = 'FE' if arm=='iE' else 'A'+arm[-1]
                rel = np.max(abs(self.log(arm,end,'path')/self.log(ref,end,'path')-1))
                print('matched total path max relative discrepancy',arm,ref,rel)

    def controls(self):
        print('Exploratory within-start persistence and changes, pooled panels')
        for s in 'CE':
            ref = 'A'+s
            for a in 'MVBmvbZRFUI':
                arm = a+s
                for t in (64,SHORT):
                    u,v = self.value(arm,t),self.value(ref,t)
                    self.show(f'{t} {arm}-{ref} R10',u-v)
                    self.show(f'{t} {arm}-{ref} absolute R10',abs(u-v))
                    if t==SHORT:
                        self.show(f'{arm}-{ref} choice change',1-self.value(arm,t,'same'+s))
                        wrong = self.value(arm,t,'bothwrong'+s)/(1-self.value(ref,t,'acc'))
                        self.show(f'{arm} same choice given {ref} wrong',wrong)
                        self.show(f'{arm}-{ref} rank 1 share',self.delta(arm,ref,t,'rank1'))
                        self.show(f'{arm}-{ref} rank 3 share',self.delta(arm,ref,t,'rank3'))
                        self.show(f'{arm}-{ref} H',self.delta(arm,ref,t,'H'))
                        self.show(f'{arm}-{ref} G',self.delta(arm,ref,t,'G'))
                        print('rank correlation',arm,ref,t,f'{rho(u,v):.6f}')
                        inversions(f'{arm}-{ref} +{t}',u,v)
            for a,b in ('RZ','FR','mM','vV','bB'):
                for t in (64,SHORT):
                    for f in ('R10','acc','Dloss'):
                        self.test(a+s,b+s,t,f)
        for a,b in [('AC','AE'),('AE','AW'),('AC','KC'),('FE','IE'),('FE','iE'),('FC','IC'),
                    ('AE','FE'),('AC','FC'),('AD','AE'),('AD','AC'),('AC','NC')]:
            for t in (SHORT,BASE):
                if (a,t) not in INDEX or (b,t) not in INDEX:
                    continue
                for field in ('R10','pair','R9','H','L','middle','old2H','G','Gfixed','I','Dloss',
                              'Rextra','acc','ce','rank1','rank3','rank4plus','rankmean','y_rank'):
                    self.test(a,b,t,field)
                self.show(f'{t} {a}-{b} abs R10',abs(self.delta(a,b,t)))
                self.rank(f'{t} {a}-{b} R10 rho',self.value(a,t),self.value(b,t))
                inversions(f'{a}-{b} +{t}',self.value(a,t),self.value(b,t))
        print('Raw per-start R10, pooled test panels')
        cells = [('T',0),('N',0)]+[(a,t) for t in (SHORT,BASE) for a in END if (a,t) in INDEX]
        print('seed',*(f'{a}{t}' for a,t in cells))
        values = np.stack([self.value(a,t) for a,t in cells],1)
        for seed,row in zip(self.z['seeds'],values,strict=True):
            print(seed,*[f'{x:.6f}' for x in row])


def report(data):
    r = Results(data)
    print('Paired starts',r.n,'PCG64 20000 paired percentile bootstrap seed',TEST+4)
    print('Bounds conditional on shared panels, pointwise, no multiplicity adjustment.')
    print('PASS requires 95% limits beyond threshold. UNCERTAIN passes point only. MISS fails point.')
    print('Main analysis, equal mean of the two panel estimates')
    r.predictions()
    r.histories()
    r.tables()
    r.controls()
    if r.n>10:
        late = Results({'seeds':data['seeds'][10:],'score':data['score'][10:]})
        late.late()
    for i in range(2):
        print('Repeat on panel',i,'quartets',TEST+i,'iid',TEST+2+i)
        r.s = data['score'][:,i]
        r.predictions()


if __name__=='__main__':
    report(load() if sys.argv[1:] in ([],['report']) else gather(int(sys.argv[1])))
