"""Only the 5428xxx development seeds. Exercise the full training and dose path."""
from train import *
from panel import panel,design,split,hidden

def stack(records):
    return {k:np.stack([d[k] for d in records]) for k in records[0]}

def dev(n):
    c = Chain(n)
    c.reset(init(DEV+40,n),0,DEV+200)
    dst = Chain(n,len(ARMS))
    last = 0
    for j,age in enumerate(AGES):
        tic = monotonic()
        c.advance(age-last)
        last = age
        states = c.state()[:,0].copy()
        records = []
        for i in range(n):
            w = states[i,0].astype(float)
            cal = panel(DEV+300+i,NCAL,NCAL)
            fit = panel(DEV+400+i,NDOSE)
            for x,y,_ in cal,fit:
                np.testing.assert_array_equal(x.argsort(-1)[:,:,-2],y)
            di = design(w,cal,fit)
            records.append(di)
            print('dev',i,age,'dose checks',di['fit'][:,0].astype(int)[0],di['fit'][:,1].astype(int))
            gd,gt,gm = di['g'].reshape(3,-1)
            d,t = di['delta'][4:6]
            assert abs(gd@t)+abs(gt@d)<1e-10
            if np.any(di['delta']):
                assert min(gd@d,gt@t)>-1e-10
            ss = split(w)
            q,y,_ = fit
            h = hidden(q,w).reshape(-1,16)
            z = (h@ss[-1].T).reshape(len(y),4,10)
            top = (z.argmax(2)==y).all(1)
            for k,label in enumerate(BASE):
                step = di['delta'][ARMS.index(label)].reshape(10,16)
                z1 = (h@(ss[-1]+step*.9999999).T).reshape(z.shape)
                z2 = (h@(ss[-1]+step*1.0000001).T).reshape(z.shape)
                a = (z1.argmax(-1)==y).all(1)
                b = (z2.argmax(-1)==y).all(1)
                correct,lost = di['fit'][k,:2]
                assert top.sum()==correct and (top&~a).sum()<=lost<=(top&~b).sum()
        obs = dst.path(states,age,DEV+500+j,stack(records))
        print('max residual',obs['work'][...,2].max(),'elapsed',monotonic()-tic)
        assert obs['work'][...,2].max()<1e-4
        np.testing.assert_array_equal(obs['w'][:,0,0],states[:,0])
        store(file('dev',n,age),**obs)
        store(file('devdesign',n,age),**stack(records))
        np.savez(file('devstate',n,age),s=states)
        # The suffix resets CUDA RNG. Each dev prefix segment has its own fresh key.
        th.cuda.manual_seed(DEV+250+j)
    resources()

if __name__=='__main__':
    dev(int(sys.argv[1]))
