"""Does the advantage on returning to ordinary training require inherited Adam state?"""
from late import *
from paired import Table,signs
from time import process_time

RULES=('N','D','C','m0','local','yoke','v4','opposite','mean')
HORIZONS=(64,1024)


def learners():
    from train import Chain,th
    class Fixed(Chain):
        def step(self):
            self.inputs()
            g,_=self.gradients()
            self.v.addcmul_(g,g)
            self.t.add_(1)
    class Running(Chain):
        def step(self):
            if self.donor is None:
                k=2*RULES.index('yoke')
                self.donor=th.tensor([[k,k+1],[1,0]],device='cuda')
            super().step()
    base=Fixed(GROUP,('N','N'),raw=2)
    arms=tuple(k if k in ('D','C') else 'N' for k in RULES[:-1] for _ in range(2))
    return base,Running(GROUP,arms,raw=2)


def run():
    from train import resources,th
    est,tr=learners()
    states,scales=[],[]
    t0=monotonic()
    for g in (0,64,128):
        w=start(file('main',g),('D','C'))
        z=load(file('late',g))
        clean=w.copy()
        clean[:,:,2]=0
        est.start(clean,CUT,2339910+g//GROUP)
        est.advance(256)
        power=est.state()[:,:,2]/256
        assert np.isfinite(power).all()
        scales.append(np.stack([w[:,:,2],power],1))
        a=np.tile(w[:,None],(1,len(RULES)-1,1,1,1))
        a[:,RULES.index('m0'),:,1]=0
        a[:,RULES.index('local'),:,1]=0
        a[:,RULES.index('local'),:,2]=power
        a[:,RULES.index('v4'),:,2]*=4
        a[:,RULES.index('opposite'),0,2]*=.5
        a[:,RULES.index('opposite'),1,2]*=2
        tr.start(a.reshape(GROUP,-1,3,432),CUT,TRAIN+2000+g)
        snapshots=[]
        last=0
        for j,(dt,span) in enumerate(zip(HORIZONS,(32,128))):
            tr.advance(dt-last-span)
            avg=th.zeros((GROUP,2,432),device='cuda',dtype=th.float64)
            for _ in range(span):
                tr.graph.replay()
                avg+=tr.w[:,:2]
            actual=tr.w.cpu().numpy().reshape(GROUP,-1,2,432)
            np.testing.assert_array_equal(actual[:,0],z['w'][:,1:3,j])
            s=tr.stats.cpu().numpy()
            np.testing.assert_allclose(s[:,10:12,:2],s[:,[1,0],:2],rtol=1.e-5,atol=1.e-6)
            rows=np.concatenate((actual,(avg/span).float().cpu().numpy()[:,None]),1)
            assert np.isfinite(rows).all()
            snapshots.append(rows)
            last=dt
        states.append(np.stack(snapshots,1))
        print('restored both N arms exactly, yoke lengths match',g,'seconds',round(monotonic()-t0,3))
    put(ROOT/'release_w.npz',w=np.concatenate(states),power=np.concatenate(scales),arms=RULES,steps=HORIZONS)
    resources()


def score():
    z=load(ROOT/'release_w.npz')
    w=z['w']
    initial=load(ROOT/'late_end.npz')['w'][:,1:3,0]
    out,base=[],[]
    for i,paths in enumerate(w):
        x=np.random.default_rng([TEST+i,14]).normal(size=(4096,10))
        y=(-x).argsort(1)[:,[1,0,2]]
        def value(flat):
            net=unpack(flat)
            h,_=field.states(net,x)
            logits=h[-1]@net[2].T
            p=logits.argmax(1)
            return np.r_[(p[:,None]==y).mean(0),logits.std(1).mean()]
        out.append(np.stack([value(v) for v in paths.reshape(-1,432)]).reshape(len(HORIZONS),len(RULES),2,4))
        base.append([value(v) for v in initial[i]])
        if (i+1)%64==0:print('release',i+1,'CPU',round(process_time(),3))
    put(ROOT/'release_obs.npz',data=np.stack(out),base=np.array(base),arms=RULES,steps=HORIZONS)


def report():
    z=load(ROOT/'release_obs.npz')
    n=len(z['data'])
    t=Table(n,BOOT+63)
    d=load(ROOT/'late_obs.npz')
    position=list(d['keys']).index('positive')
    pulse=load(ROOT/'late_pred.npz')['features']
    print('Restoring ordinary training. Secondary mechanism study n',n)
    print('conditioning on D,C training source, hit, max wrong, third wrong, logit SD at release')
    print(z['base'].mean(0))
    diff=lambda x:x[...,0]-x[...,1]
    base=diff(z['base'][:,:,0])
    t.add('D−C at release',base)
    final=diff(d['metrics'][:,-1,1:3,0])
    t.add('terminal improvement over cut',final-diff(d['metrics'][:,0,1:3,0]))
    t.add('fraction D more accurate at terminal',final>0)
    t.add('fraction D behind at terminal',final<0)
    t.add('fraction same sign of E at terminal',diff(d['metrics'][:,-1,1:3,position])==0)
    early=diff(pulse[:,1:3,4])
    for mask,label in [(early==0,'same E sign'),(early>0,'D alone E+'),(early<0,'C alone E+')]:
        t.ratio('terminal D−C by release sign, '+label,mask*final,mask)
    for h,dt in enumerate(HORIZONS):
        q=z['data'][:,h]
        for name,m in zip(RULES,q.mean(0)):
            print('after',dt,name,m.round(6))
        hit=lambda key:q[:,RULES.index(key),:,0]
        gap=lambda key:diff(hit(key))
        own=hit('D')[:,0]-hit('C')[:,1]
        t.add(f'{dt} keep D vs keep C',own)
        t.add(f'{dt} N gap minus continued gap',gap('N')-own,.01 if h==0 else -np.inf)
        t.add(f'{dt} N gap minus initial gap',gap('N')-base)
        t.add(f'{dt} effect of C instead of D batches',hit('C')-hit('D'),.01 if h==0 else -np.inf)
        t.add(f'{dt} C vs D from D',hit('C')[:,0]-hit('D')[:,0])
        t.add(f'{dt} C vs D from C',hit('C')[:,1]-hit('D')[:,1])
        for key in RULES:
            lo=0 if key in ('mean','local') or (key=='m0' and h==0) else -np.inf
            t.add(f'{dt} D−C under '+key,gap(key),lo)
            t.add(f'{dt} change in contrast under '+key,gap(key)-gap('N'))
            t.add(f'{dt} terminal hit sign from '+key,signs(final,gap(key)))
        t.add(f'{dt} mean W hit gain vs N',hit('mean')-hit('N'))
        # Index pairs of arms trained at the two different weights, never transfer weights across networks.
        t.add(f'{dt} local vs N hit',hit('local')-hit('N'))
        t.add(f'{dt} opposite v vs N hit',hit('opposite')-hit('N'))
    t.report()




def fresh():
    tr=chain(GROUP,len(KEPT))
    history=[]
    now=monotonic()
    for g in range(192,512,GROUP):
        w=start(file('main',g))
        tr.start(w,CUT,TRAIN+2000+g)
        q=tr.frames([CUT+h for h in HORIZONS])
        history.append(np.concatenate((w[:,:,None,0],q['w']),2))
    print('held short switches, seconds',monotonic()-now)
    put(ROOT/'release_fresh.npz',arms=KEPT,steps=(0,)+HORIZONS,w=np.concatenate(history))


def fresh_score():
    d=load(ROOT/'release_fresh.npz')
    metrics=[]
    for i,ws in enumerate(d['w']):
        x=np.random.default_rng([TEST+192+i,14]).normal(size=(4096,10))
        y=(-x).argsort(1)[:,[1,0,2]]
        def value(w):
            pick=field.states(unpack(w),x)[1].argmax(1)
            return (pick[:,None]==y).mean(0)
        metrics.append([[value(w) for w in path] for path in ws])
    put(ROOT/'release_holdout.npz',data=np.stack(metrics),arms=KEPT,steps=d['steps'])


def fresh_report():
    z=load(ROOT/'release_holdout.npz')
    q=z['data']
    print('320 new short continuations, columns hit, maximum, third')
    t=Table(len(q),BOOT+64)
    for j,k in enumerate(KEPT):
        print(k,q[:,j].mean(0).round(6))
    for a,b in [('D','C'),('D','N'),('D/C','C'),('N','C')]:
        x=q[:,KEPT.index(a)]-q[:,KEPT.index(b)]
        for j,age in enumerate(z['steps']):
            test=a=='D' and b=='C' and j
            name=f'+{age} {a}−{b} '
            t.add(name+'hit',x[:,j,0],0 if test else -np.inf)
            t.add(name+'wrong1',x[:,j,1])
            t.add(name+'wrong3',x[:,j,2])
            if j:
                t.add(name+'hit change',x[:,j,0]-x[:,0,0],.01 if test and j==1 else 0 if test else -np.inf)
                t.add(name+'greater improvement',x[:,j,0]>x[:,0,0])
    t.report()


if __name__=='__main__':
    mode=sys.argv[1]
    dict(train=run,score=score,report=report)[mode]()
    dict(train=fresh,score=fresh_score,report=fresh_report)[mode]()
