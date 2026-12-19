"""Paired bootstrap from per-cell sufficient statistics. Includes estimation noise diagnostics."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from exact import orders
from task import CELLS, LENGTHS, ROOT, WIDTHS, kernel


def select(n=None,d=None):
    return tuple(j for j,(a,b) in enumerate(CELLS) if (n is None or n==b) and (d is None or d==a))


ALL = select()
SHORT = select(3)+select(4)+select(5)
LONG = select(8)+select(9)+select(10)


def diff(a,b):
    return {a:1,b:-1}


def edges(t,kind,rival=None):
    return {f'{t}.sign.{arm}.{k}':weight/2 for arm in 'BC'
            for k,weight in ([(kind,1)] if not rival else [(kind,1),(rival,-1)])}


def fmt(x):
    return f'{x:.6f}'


def interval(x,tail=.025):
    finite = np.isfinite(x[1:])
    if not finite.any():
        return fmt(x[0])+' [undefined]'
    low,high = np.quantile(x[1:][finite],[tail,1-tail])
    return f'{x[0]:.6f} [{low:.6f},{high:.6f}]'+('' if finite.all() else f' {sum(~finite)} undefined')


class Report:
    def __init__(self,path):
        with np.load(path) as z:
            data = z['stats']
            self.stats = dict(zip(z['keys'],data))
        self.count = n = data.shape[2]
        rng = np.random.default_rng(1685000)
        self.draw = np.vstack([np.ones(n),np.eye(n)[rng.integers(n,size=(20000,n))].sum(1)])
        self.passed = []

    @lru_cache(maxsize=8)
    def values(self,name,cells,boot):
        vals = self.stats[name][list(cells)]
        weights = self.draw if boot else self.draw[:1]
        a,b,c = (weights@vals.transpose(1,0,2).reshape(self.count,-1)).reshape(len(weights),len(cells),3).transpose(2,0,1)
        # Split-panel estimates of squared norms can be nonpositive.
        with np.errstate(invalid='ignore',divide='ignore'):
            result = a/np.sqrt(np.where((b>0)&(c>0),b*c,np.nan))
        return result

    def estimate(self,expr,cells=ALL,boot=True):
        terms = {expr:1} if isinstance(expr,str) else expr
        return sum(v*self.values(k,cells,boot).mean(1) for k,v in terms.items())

    def test(self,tag,expr,op,value,cells=ALL):
        x = self.estimate(expr,cells)
        q = .025 if op=='>' else .975
        ok = np.quantile(x[1:],q)>value if op=='>' else np.quantile(x[1:],q)<value
        self.passed.append(ok)
        print(f"{tag:<37} {op}{value:.2f}  {interval(x)}  {'pass' if ok else 'miss'}")

    def show(self,expr,cells=ALL,label=''):
        print(f'{label or expr:<37}',interval(self.estimate(expr,cells)))

    def row(self,labels,cells):
        return ' '.join(fmt(self.estimate(k,cells,False)[0]) for k in labels)

    def table(self,title,keys,by_width=False):
        print('\n'+title)
        print(('d ' if by_width else '')+'n '+' '.join(k if isinstance(k,str) else str(k) for k in keys))
        for n in LENGTHS:
            for d in (WIDTHS if by_width else (None,)):
                print(*([d] if d else []),n,self.row(keys,select(n,d)))

    def primary(self):
        print('PRIMARY, paired start bootstrap, pointwise 95% intervals, 20000 draws')
        print('Starts',self.count,'cells',len(CELLS),'No outcomes excluded. Cosines pool dot products within cells.')
        for n,op in ((5,'<'),(10,'>')):
            for k in ('G.pair','128.BC.r'):
                self.test('P1 n'+str(n)+' '+k,k,op,0,select(n))
        self.test('P1 n4 128.NZ.r','128.NZ.r','>',0,select(4))
        for t,k,cut in [(128,'LF',.20),(128,'JI',.30),(128,'lf',.25),(512,'JI',.15)]:
            key = f'{t}.diff.{k}'
            self.test('P2 '+key,key,'>',cut)
        for a,b,cut in [('J','I',.10),('L','F',0)]:
            self.test('P2 512 q('+a+')−q('+b+')',diff('512.q.'+a,'512.q.'+b),'>',cut)
        for rival,cut in [(None,.65),('zero',.06),('H',.06)]:
            label = 'P3 128 signs G'+('−'+rival if rival else '')
            self.test(label,edges(128,'G',rival),'>',cut)
        print('Passed',sum(self.passed),'of',len(self.passed),'pointwise thresholds. No joint coverage claim.')

    def geometry(self):
        print('\nFrozen label-space and zero-recurrence controls')
        print('n label_2 label_3 κN κZ Hermite_cosine theoretical_R0 measured_R0 last_pair two_steps full_G')
        for n in LENGTHS:
            gram = orders(n)
            c = [float(h)/np.sqrt(float(a*b)) for a,b,h in gram[2:]]
            k = kernel(n)
            x,y = k[:,:2]
            zero = (x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum())
            u,v = k[:,2,-1]
            print(n,*map(fmt,(*c,u,v,np.sign(u*v),zero)),
                  self.row(['G.zero','G.last','G.two','G.pair'],select(n)))
        self.table('Raw recurrent force → expected Adam direction → 128 and 512 cumulative movement',
                   'G.pair G.pair.adam 128.BC.r 512.BC.r G.hard G.hard.adam 128.NZ.r 512.NZ.r'.split(),True)
        self.table('Integration sensitivity, recurrent pair and hard gradients. Orbit uses independently estimated D.',
                   'G.pair.panel0 G.pair.panel1 G.pair.orbit G.snr.B G.snr.C G.hard.orbit G.pair.strength2 G.hard.strength2'.split())
        self.table('One batch vs actual instantaneous Adam directions. At 1 learning rate is zero.',
                   '1.BC.grad 1.BC.adam 128.BC.grad 128.BC.adam 512.BC.adam 1.NZ.adam 128.NZ.adam 512.NZ.adam'.split())
        for k in ('G.zero','G.last','G.two','G.pair','G.pair.orbit','G.pair.adam','128.BC.r','512.BC.r','128.NZ.r'):
            for n in (4,5,6):
                self.show(k,select(n),f'n{n} {k}')

    def learning(self):
        self.table('Causal projection t along Z−N for hard switches and along K−N for l,f and v,u',
                   '128.diff.LF 128.diff.JI 128.diff.lf 128.diff.vu 512.diff.LF 512.diff.JI 512.diff.lf 512.diff.vu'.split(),True)
        self.table('Projection onto hard and pair initial gradient contrasts, early weight contrasts at 128',
                   'D.LF D.JI D2.LF D2.JI 128.Z.L 128.Z.F 128.Z.J 128.Z.I 128.K.l 128.K.f'.split())
        self.table('Gradient control with incoming and matched norms, mean retained proportions and mismatch',
                   'match.fnorm match.lnorm match.udose match.vdose match.fscale match.lscale match.maxerr'.split())
        self.table('Position vs strength at 128. Norm² ratios and cosines distinguish dose from direction.',
                   '128.Z.F.ratio2 128.Z.L.ratio2 128.Z.F.cos 128.Z.L.cos 128.K.u.ratio2 128.K.v.ratio2 128.K.u.cos 128.K.v.cos'.split())
        self.table('Does the pair projection of N−Z reproduce Z? Mean square error relative to staying with N.',
                   'D2.vs.D.cos D2.vs.D.mse 128.Z.K 128.Z.K.cos 128.Z.K.mse 512.Z.K 512.Z.K.cos 512.Z.K.mse 512.Z.R.mse'.split())
        for cells,label in ((ALL,'all'),(SHORT,'n3:5'),(LONG,'n8:10')):
            for k in ('D2.vs.D.cos','D2.vs.D.mse','128.Z.K.mse','512.Z.K.mse',
                      '128.diff.vu','512.diff.vu','128.diff.LF.cos','512.diff.JI.cos'):
                self.show(k,cells,label+' '+k)
        self.table('Probability of matching Z when N and Z learned decisions differ. Counts per start across 16384 draws.',
                   '512.disagree 512.bothdis 512.q.L 512.q.F 512.q.J 512.q.I 512.q.l 512.q.f 512.q.K 512.q.R'.split(),True)
        for a,b in ('JI','LF','lf','vu'):
            for k in ('q','q0','q1','strictq','bothq','keep'):
                self.show(diff('512.'+k+'.'+a,'512.'+k+'.'+b),label='512 '+k+' '+a+'−'+b)
        self.table('Agreement decomposition, all rows. N errors measured against the native runner-up.',
                   '512.NZ.same 512.NZ.old 512.NZ.new 512.NZ.strictnew 512.NZ.err 512.BC.same 512.BC.old 512.BC.new 512.BC.strictnew'.split())
        self.table('Decisions at 512 for ordinary, additive, stochastic repeat, and the signed switch.',
                   '512.choice.N.N 512.choice.Z.N 512.choice.Z.Z 512.NA.new 512.ZA.new 512.NR.new 512.NK.new 512.ZK.new 512.NZ.bothchange'.split())
        for k in ('512.NZ.same','512.NZ.new','512.BC.same','512.BC.new','512.NR.new','512.NA.new'):
            for n in (3,5,10):
                self.show(k,select(n),f'n{n} {k}')

    def signs(self):
        for t in (128,512):
            print(f'\nRecurrent edge forecast at {t} for pure pair arms, equal arms, starts and cells')
            for kind in ('G','Adam','H','zero','last','two','hard','A','P','first','other'):
                self.show(edges(t,kind),label='sign '+kind)
                self.show({f'{t}.cos.{arm}.{kind}':.5 for arm in 'BC'},label='cos '+kind)
            print('n G H R0 last two hard additive other')
            for n in LENGTHS:
                print(n,self.row([edges(t,k) for k in ('G','H','zero','last','two','hard','A','other')],select(n)))
            self.table(f'Cumulative movement signs at {t}, i input, r recurrent, o readout.',
                       [f'{t}.{pair}.s{m}' for pair in ('NZ','BC') for m in ('all','i','r','o')]+[f'{t}.NR.sall',f'{t}.NA.sall'])
            self.table(f'Forecast from initial position-specific force, actual weight contrast signs at {t}',
                       [f'{t}.predict.{m}' for m in ('NZ','NK','FL','IJ','fl','uv')]+
                       [f'{t}.predict.{m}.other' for m in ('NZ','FL','IJ')])
            for k in ('FL','IJ','fl'):
                self.show(diff(f'{t}.predict.{k}',f'{t}.predict.{k}.allD'),label='sign pos-specific minus all-D '+k)

    def spread(self):
        print('\nHeterogeneity. Numerator strictly positive / negative / zero across starts, no weighting.')
        print('d n G.pair 128.BC.r 128.NZ.r 128.diff.LF 128.diff.JI 512.diff.JI 512.q.L−F 512.q.J−I')
        for j,(d,n) in enumerate(CELLS):
            def numerator(k):
                return self.stats[k][j,:,0]
            def tally(a):
                return f'{sum(a>0)}/{sum(a<0)}/{sum(a==0)}'
            values = [numerator(k) for k in ('G.pair','128.BC.r','128.NZ.r','128.diff.LF','128.diff.JI','512.diff.JI')]
            values.extend(numerator('512.q.'+a)-numerator('512.q.'+b) for a,b in ('LF','JI'))
            print(d,n,*map(tally,values))
        for d in WIDTHS:
            for n in (4,5,6):
                for k in ('G.pair','128.BC.r','128.NZ.r'):
                    self.show(k,select(n,d),f'{d}x{n} {k}')

    def audit(self):
        print('\nTraining row checks, summed over starts and widths. Ties and exact mask borders retained.')
        print('n rows ties borders high F L I J')
        for n in LENGTHS:
            print(n,*[int(self.stats['rows.'+k][list(select(n)),:,0].sum())
                      for k in 'count ties borders high F L I J'.split()])
        print('maximum gradient dose mismatch',np.max(self.stats['match.maxerr'][:,:,0]))
        keys = [f'512.choice.{k}.tie' for k in 'NZFLIJBCKflARuv']
        print('max 512 choice tie rate across cells and arms',
              max(self.values(k,ALL,False).max() for k in keys))
        print('minimum per-cell denominator, disagreements',
              min(self.stats['512.disagree'][:,:,0].sum(1)),
              'strict',min(self.stats['512.strictdis'][:,:,0].sum(1)),
              'both new',min(self.stats['512.bothdis'][:,:,0].sum(1)))


if __name__=='__main__':
    report = Report(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'metrics.npz')
    report.primary()
    report.geometry()
    report.learning()
    report.signs()
    report.spread()
    report.audit()
