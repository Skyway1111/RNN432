"""Regenerate the quantitative report from the archived per-start arrays."""
from spec import *
from score import METRICS,PMETRICS,SCORED,IID

DRAWS = 20000
MODELS = ('16x10','4x3','16x3')
A,K = AGES.index(8192),GRID.index(4096)
J = SCORED.index('J')


def samples(rng):
    draws = rng.integers(COUNT,size=(DRAWS,COUNT))
    w = np.stack([np.bincount(b,minlength=COUNT) for b in draws])
    return np.vstack((np.ones(COUNT),w))/COUNT


def interval(x):
    assert np.isfinite(x).all()
    return x[0],*np.percentile(x[1:],[2.5,97.5])


def fmt(x):
    v,l,h = interval(x)
    return f'{v:+.6f} [{l:+.6f},{h:+.6f}]'


def forecast(weights,raw):
    obs = weights@raw
    col = lambda k: obs[:,PMETRICS.index(k)]
    return dict(wrong_f1=2*col('right_wrong')/(col('wrong')+col('wrong_n')),
                orientation=col('wrong_order')/col('wrong_n'),
                parameter_err=col('weight_sse')/col('weight_true'),
                logit_err=col('score_sse')/col('score_true'))


class Study:
    def __init__(self,name,b):
        self.name,self.b = name,b
        self.a = data(HERE/f'{name}.npz')
        self.fixed = data(HERE/f'fixed{name}.npz')
        self.repeat = data(HERE/f'repeat{name}.npz')['scores']
        self.obs = self.a['obs']
        self.pred = self.a['predicted']
        self.align = self.a['align']
        assert self.obs.shape==(COUNT,3,len(GRID),len(SCORED),len(METRICS))
        assert self.a['zeros'].sum()==0
        assert self.a['errors'][:,:,:2].max()<2e-6
        np.testing.assert_array_equal(self.a['end'][:,0,-self.d**2:],self.a['end'][:,0,self.d:self.d+self.d**2])
        np.testing.assert_array_equal(self.a['pred'][:,0,-self.d**2:],self.a['pred'][:,0,self.d:self.d+self.d**2])
        np.testing.assert_array_equal(self.obs[:,:,:,0,6:10],0)
        assert np.unique(self.a['x'].reshape(-1,int(name.split('x')[1])),axis=0).shape[0]==COUNT*3*len(GRID)*3

    @property
    def d(self):
        return int(self.name.split('x')[0])

    def col(self,s='M',metric='R',a=A,k=K):
        return self.obs[:,a,k,SCORED.index(s),METRICS.index(metric)]

    def delta(self,x='M',y='N',metric='R',a=A,k=K):
        return self.b@(self.col(x,metric,a,k)-self.col(y,metric,a,k))

    def pred_at(self,name,k=1,a=A):
        return forecast(self.b,self.pred[:,a,k,PREDS.index(name)])

    def cosine(self,m=0,k=K,kind=0,a=A):
        return self.b@self.align[:,a,k,m,kind]


def tests(big,tiny):
    checks = []
    def test(label,x,threshold=0.,side='>'):
        v,l,h = interval(x)
        ok = l>threshold if side=='>' else h<threshold
        checks.append(ok)
        print('PASS' if ok else 'MISS',f'{label} {side}{threshold:g}',fmt(x))
    r = big.delta()
    test('P1 R M-N',r,.025)
    test('P1 R U-N',big.delta('U'))
    for x,y in [('M','D'),('A','B'),('M','H'),('H','N')]:
        test('P2 R '+x+'-'+y,big.delta(x,y))
    test('P2 accuracy M-N',big.delta(metric='accuracy'))
    test('P3 R M-N minus +128',r-big.delta(k=2))
    test('P3 R M-N minus 2048 start',r-big.delta(a=0))
    test('P3 R M-N at 32768',big.delta(a=2))
    test('P3 R M-N d4',tiny.delta())
    test('P3 R M-N minus d4',r-tiny.delta())
    test('P4 sum cosine N',big.cosine(),-.1,'<')
    test('P4 sum cosine M-N',big.cosine(1)-big.cosine(),.10)
    test('P5 wrong changes M',big.delta(metric='wrong'),.01)
    p = big.pred_at('P')
    f = p['wrong_f1']
    test('P6 P wrong F1 +32',f,.55)
    for base in ('Q','Z','T','V'):
        test('P6 P-'+base+' wrong F1 +32',f-big.pred_at(base)['wrong_f1'],.15)
    test('P6 P logit MSE/zero +32',p['logit_err'],.70,'<')
    late = big.pred_at('P',2)
    test('P6 P wrong F1 +128',late['wrong_f1'],.35)
    test('P6 P wrong F1 +32 minus +128',f-late['wrong_f1'])
    test('P6 P orientation +128',late['orientation'],.70)
    test('P6 d4 P wrong F1 +32',tiny.pred_at('P')['wrong_f1'],.30)
    test('P7 CE C-J',big.delta('C','J','loss'))
    test('P7 wrong changes J-F',big.delta('J','F','wrong'))
    test('P8 sum cosine N +32',big.cosine(k=1),-.5,'<')
    test('P8 instant minus sum cosine N',big.cosine(kind=1)-big.cosine())
    print('Pointwise passes',sum(checks[:15]),'of 15 primary,',sum(checks[15:]),'of',len(checks)-15,'supplemental')


def details(s):
    print('\nModel',s.name,'start count',COUNT,'init',s.a['init'][[0,-1]],'archive',
          digest(*s.a.values()),'fixed',digest(*s.fixed.values()),'repeat',digest(s.repeat))
    print('Nonzero-target unmatched blocks',s.a['zeros'].sum(),'max relative norm discrepancy by block a,E,O,F')
    print('gradient/step excl zero sources, realized post-FP32 move incl zero sources')
    print(s.a['errors'].max((0,1)))
    print('Fork age R pair high low accuracy CE')
    for age,m in zip(AGES,s.a['initial'].mean(0)):
        print(age,*[f'{x:.6f}' for x in m[:6]])
    print('Primary end, '+ ' '.join(METRICS))
    for name,m in zip(SCORED,s.obs[:,A,K].mean(0)):
        print(name,*[f'{x:.7g}' for x in m])
    print('Primary paired contrasts, 95% intervals, R and accuracy win counts include ties in denominator')
    for x,y in [('M','N'),('U','N'),('H','N'),('D','N'),('A','N'),('B','N'),('M','B'),('M','A'),
                ('G','N'),('L','N'),('M','G'),('M','L'),('U','M'),('J','N'),('M','J'),('J','C')]:
        print(x+'-'+y,*(kind+' '+fmt(s.delta(x,y,kind)) for kind in ('R','accuracy','loss')),
              'wins',*(int((s.col(x,k)>s.col(y,k)).sum()) for k in ('R','accuracy')))
    for kind in ('R','accuracy','loss'):
        a,b,m = (s.delta(x,metric=kind) for x in ('A','B','M'))
        print(kind,'factorial mean remove e into F',fmt((a+m-b)/2),'remove f into E',fmt((b+m-a)/2),
              'interaction M-A-B+N',fmt(m-a-b))
    print('Matched split M-N at 8192+4096 by terminal rank and choice')
    for kind in METRICS[1:4]+METRICS[6:]:
        print(kind,fmt(s.delta(metric=kind)))
    print('Repeat larger panels vs N at 8192+4096, R pair accuracy CE')
    for i in (1,2):
        print(ARMS[i],*(fmt(s.b@(s.repeat[:,i,k]-s.repeat[:,0,k])) for k in range(4)))
    print('Energy ratios vs N. Entries are mean squared block length summed over 4096 updates.')
    print('Mixed then rescaled gradient, applied step at E,F. Applied step at input,readout. Before copying donor weights.')
    powers = s.a['stats'][:,A,K].mean(0)
    rel = powers/powers[:1]
    for arm,row in zip(ARMS,rel):
        print(arm,*[f'{x:.6g}' for x in row[:2,[1,3]].ravel()],*[f'{x:.6g}' for x in row[3,[1,3,0,2]]])
    print('Age lag N_R R(M-N) R(U-N) R(H-N) R(D-N) M-N_accuracy M-N_wrong-change. Fractions')
    for a,age in enumerate(AGES):
        for k,lag in enumerate(GRID):
            print(age,lag,f'{s.col("N",a=a,k=k).mean():.6f}',fmt(s.delta(a=a,k=k)),
                  *[f'{s.delta(x,a=a,k=k)[0]:+.6f}' for x in ('U','H','D')],
                  fmt(s.delta(metric='accuracy',a=a,k=k)),f'{s.col("M","wrong",a,k).mean():.6f}')


def pressure(s):
    print('Raw e/f cosine at 8192. 128-step windows or all available. No lag16 at +8.')
    print('arm lag',*STATS,'fixed-128 sum, fixed instant')
    for k,lag in enumerate(GRID):
        for m,name in enumerate(('N','M')):
            arr = s.align[:,A,k,m].mean(0)
            vals = ['NA' if lag<=16 and j==4 else f'{v:+.6f}' for j,v in enumerate(arr)]
            print(name,lag,*vals,*[f'{x:+.6f}' for x in s.fixed['fixed'][:,A,k+1,m,:2].mean(0)])
    for a,age in enumerate(AGES):
        for m,name in enumerate(('N','M')):
            fixed = s.fixed['fixed'][:,a,K+1,m]
            print(age,name,'sum +4096',fmt(s.cosine(m,a=a)),'fixed',fmt(s.b@fixed[:,0]),
                  'live minus fixed',fmt(s.cosine(m,a=a)-s.b@fixed[:,0]),
                  'same-batch',fmt(s.cosine(m,kind=1,a=a)),'different halves',fmt(s.cosine(m,kind=7,a=a)))
    print('Cut antagonism vs later strict R advantage, Pearson correlation across starts')
    def corr(x,y):
        b = s.b
        mx,my = b@x,b@y
        return (b@(x*y)-mx*my)/np.sqrt((b@(x*x)-mx*mx)*(b@(y*y)-my*my))
    for a,age in enumerate(AGES):
        e,f = s.fixed['mean_grad'][:,a].transpose(1,0,2)
        v = s.a['cut'][:,a,2,s.d:s.d+s.d*s.d].astype(float)
        p = 1/(np.sqrt(v/(1-.999**age))+1e-8)
        weighted = (-2*p*e*f).sum(1)/(p*(e*e+f*f)).sum(1)
        gain = s.col(a=a)-s.col('N',a=a)
        print(age,'raw cancellation',fmt(corr(s.fixed['cancel'][:,a,0,0],gain)),
              'Adam metric',fmt(corr(weighted,gain)),'initial R',fmt(corr(s.a['initial'][:,a,0],gain)))


def forecasts(s):
    print('Conditional forecasts of J. Columns age lag actual wrong changes, P F1 [95%], Q Z T V F1, P orientation, parameter and centered logit SSE/zero')
    for a,age in enumerate(AGES):
        for k,lag in enumerate(GRID[:3]):
            n = s.pred[:,a,k,0,-1].sum()
            p = s.pred_at('P',k,a)
            print(age,lag,int(n),fmt(p['wrong_f1']),*[f'{s.pred_at(j,k,a)["wrong_f1"][0]:.6f}' for j in 'QZTV'],
                  fmt(p['orientation']),fmt(p['parameter_err']),fmt(p['logit_err']))
    print('Primary +32 counts, observed wrong -> wrong, predicted, exact, F1, orientation, parameter and centered score MSE/zero')
    for k,name in enumerate(PREDS[1:],1):
        z = s.pred[:,A,1,k].sum(0)
        print(name,*map(int,z[[9,1,3]]),*(fmt(x) for x in s.pred_at(name).values()))


if __name__=='__main__':
    rng = np.random.default_rng(BASE+7000)
    b,c = samples(rng),samples(rng)
    big,tiny,bridge = studies = [Study(model,weights) for model,weights in zip(MODELS,(b,c,b))]
    print('RNN432 sharing-pressure f82d2b974f008f2b | #2116 and #2132 | 95% paired percentile, 20000 draws, no multiplicity correction')
    print('Effects are absolute fractions. Primary 16x10, age 8192+4096 unless marked. Positive R and accuracy are improvements. Lower CE is better.')
    tests(big,tiny)
    for kind in ('R','accuracy'):
        print('Exploratory M-N',kind,'4x3 minus 16x3',fmt(tiny.delta(metric=kind)-bridge.delta(metric=kind)),
              '16x3 minus 16x10',fmt(bridge.delta(metric=kind)-big.delta(metric=kind)))
    for s in studies:
        details(s)
        pressure(s)
        forecasts(s)
