"""Secondary comparisons. The first observed suffix is reused as development data for the redraw."""
from report import *
from transfer import ORDER


def curvature(b,big):
    z = data(HERE/'extra.npz')
    print('\nExploratory class and path controls on native path, 16x10 from 8192',digest(*z.values()))
    np.testing.assert_array_equal(z['w'][:,:2],big.a['pred'][:,:2])
    np.testing.assert_array_equal(z['out'][:,:,0,:2],big.pred[:,1,:,:2])
    names = ('P','block','trace','ray','pair')
    print('J=joint, C=no cross-block response. F1 on changed mistakes. Last column centered logit MSE/zero')
    for k,lag in enumerate(GRID[:3]):
        for i,outcome in enumerate(('J','C')):
            raw = z['out'][:,k,i]
            actual = raw[:,0,9].sum()
            heads = [forecast(b,raw[:,h]) for h in range(1,len(names)+1)]
            for name,h in zip(names,heads):
                print(lag,outcome,name,'n',int(actual),fmt(h['wrong_f1']),'P minus this',
                      fmt(heads[0]['wrong_f1']-h['wrong_f1']),fmt(h['logit_err']))
            print('pair-trace wrong F1',fmt(heads[4]['wrong_f1']-heads[2]['wrong_f1']))


def graded(s):
    z = data(HERE/f'grid{s.name}.npz')
    a = z['scores']
    b = s.b
    print('\nIndependent suffix',s.name,digest(*z.values()),'max match error',z['error'])
    print('Routes R [95%] R minus N [95%], accuracy minus N [95%], CE minus N [95%]')
    def col(name,key='R'):
        return a[:,ORDER.index(name),METRICS.index(key)]
    for name in ORDER:
        print(name,fmt(b@col(name)),*(fmt(b@(col(name,m)-col('N',m))) for m in ('R','accuracy','loss')))
    print('Redraw R first contrast, second contrast, difference, sign agreement')
    for x,y in [('M','N'),('U','N'),('H','N'),('A','N'),('B','N'),('M','B'),('M','A'),('L','N')]:
        first = s.col(x)-s.col(y)
        second = col(x)-col(y)
        print(x+'-'+y,fmt(b@first),fmt(b@second),fmt(b@(second-first)),
              fmt(b@(np.sign(first)==np.sign(second))),'both zero',sum((first==0)&(second==0)))
    for metric in ('R','accuracy'):
        def avg(x,y,h):
            return b@(.5*(col(x,metric)+col(y,metric))-col(h,metric))
        old = b@(.5*(s.col('A',metric)+s.col('B',metric))-s.col('H',metric))
        print(metric,'asymmetry relative to H, previous endpoint',fmt(old),'step only endpoint vs step-only h',fmt(avg('a','b','h')))
        response = np.stack([avg('+'+str(j),'-'+str(j),'H') for j in (1,2,3)]+[avg('A','B','H')])
        curve = (np.arange(1,5)[:,None]/4)**2*old
        for j,e in enumerate(response):
            print('k',.125*(j+1),fmt(e),'quadratic',fmt(curve[j]),'residual',fmt(e-curve[j]))
        print('RMSE across four aggregate contrasts for quadratic, zero, constant old endpoint',
              *(fmt(np.sqrt(np.mean((response-est)**2,0))) for est in (curve,0,old)))
    print('R interaction new suffix',fmt(b@(col('M')-col('A')-col('B')+col('N'))),
          'step-only',fmt(b@(col('L')-col('a')-col('b')+col('N'))))


def windows(b):
    z = data(HERE/'window.npz')
    print('\n128-update replay on 16x10, age8192+4096',digest(*z.values()))
    print('Cosine of summed e and f, and ||sum e+sum f||^2 / (||sum e||^2+||sum f||^2)')
    for i,arm in enumerate(('N','M')):
        print(arm,'adjacent window lengths')
        for k in range(8):
            print(2**k,*(fmt(b@z['duration'][:,k,i,j]) for j in range(2)))
        for j,stream in enumerate(('same','fresh','reverse')):
            for k,path in enumerate(('moving','endpoint','mean')):
                print(arm,stream,path,*(fmt(b@z[m][:,j,k,i]) for m in ('cos','share')))
        c = z['cos'][:,:,:,i]
        for j,stream in enumerate(('same','fresh')):
            print(arm,stream,'mean minus moving',fmt(b@(c[:,j,2]-c[:,j,0])),
                  'endpoint minus moving',fmt(b@(c[:,j,1]-c[:,j,0])))
    print('Peak relative error of summed Adam momentum identity',z['residual'].max())


def ties(s):
    # Split the net d4 improvement by whether either model tied for first on any corner.
    from recount import sample,forward
    parts = []
    for i,w in enumerate(s.a['end']):
        x,y,mass = sample(4,i,0)[:3]
        z = np.stack([forward(w[k],x,4,'M') for k in (0,2)])
        tied = (z==z.max(2,keepdims=True)).sum(2)>1
        anytie = tied.reshape(2,4,-1).any((0,1))
        success = ((z.argmax(2)==y)&~tied).reshape(2,4,-1).all(1)
        gain = success[1].astype(float)-success[0]
        parts.append(np.average(np.stack((anytie,gain*anytie,gain*~anytie)),axis=1,weights=mass))
    z = np.stack(parts)
    np.testing.assert_allclose(z[:,1:].sum(1),s.col()-s.col('N'),atol=1e-12)
    print('Exploratory 4x3 mass with any top tie across eight corners, contribution to M-N from those and from no ties')
    print(*(fmt(s.b@v) for v in z.T))


def switching(s):
    from lag import BLOCKS
    z = data(HERE/'lag.npz')
    print('\nExploratory reversal of sharing direction, 16x10 same second suffix',digest(*z.values()))
    print('Maximum gradient and step norm match error',z['error'])
    def square(beta):
        t = np.array(BLOCKS,float)
        return 1-4*beta*(1-beta**t)/(t*(1-beta*beta)*(1+beta**t))
    for metric in ('R','accuracy'):
        col = z['scores'][:,:,METRICS.index(metric)]
        time = s.b@col
        steady = .5*(time[:,2]+time[:,3])-time[:,1]
        old = s.b@(.5*(s.col('A',metric)+s.col('B',metric))-s.col('H',metric))
        observations = .5*(time[:,4::2]+time[:,5::2])-time[:,1,None]
        print(metric,'fixed orientations minus H on redraw',fmt(steady))
        print('block length, positive-first minus H, negative-first minus H, mean, beta=.9 forecast, mean minus fixed')
        for j,block in enumerate(BLOCKS):
            print(block,*(fmt(time[:,k]-time[:,1]) for k in (4+2*j,5+2*j)),
                  fmt(observations[:,j]),fmt(old*square(.9)[j]),fmt(observations[:,j]-steady))
        print('Alternating every update minus every 8',fmt(observations[:,0]-observations[:,1]),
              'reduction in distance to H vs fixed endpoint',fmt(abs(observations[:,0]-steady)-abs(observations[:,0])))
        print('RMSE across six means vs first static effect scaled by beta=.9, beta=.999, zero or full')
        for name,scale in [('momentum',square(.9)),('variance',square(.999)),('zero',0),('full',1)]:
            print(name,fmt(np.sqrt(np.mean((observations-old[:,None]*scale)**2,axis=1))))


if __name__=='__main__':
    rng = np.random.default_rng(BASE+7000)
    b,c = samples(rng),samples(rng)
    big = Study(MODELS[0],b)
    curvature(b,big)
    for s in (big,Study(MODELS[1],c),Study(MODELS[2],b)):
        graded(s)
    ties(Study(MODELS[1],c))
    windows(b)
    switching(big)
