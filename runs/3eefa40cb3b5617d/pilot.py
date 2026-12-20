from time import process_time as now
from learn import *
from cases import weights

def pilot(m=4):
    seeds, ws = weights('dev')
    t = now()
    arows = []
    delta = []
    for i,w in enumerate(ws[:m, 0]):
        net = Net.read(w)
        a = Learner(net,5508000+i,5508100+i,5508200+i)
        y = a.valid.y[:4096].reshape(-1,4)
        assert np.all(y[:,0] != y[:,1])
        np.testing.assert_array_equal(y, y[:,::-1])
        np.testing.assert_array_equal(a.valid.y[-1024:],9)
        np.testing.assert_allclose(net.feed(a.valid.x),a.valid.h,atol=1.e-11)
        rows = [a.base]
        for arm in ARMS:
            rule = a.fit(arm)
            rows.append(rule.score)
        print('dev',i,rows[0], 'P',rows[1], 'CPU',round(now()-t,2))
        arows.append(rows)
    print('validation only',('W',)+ARMS)
    print(np.mean(arows,axis=0).round(5))


def tune():
    seeds, ws = weights('dev')
    configs = [
        (144, (.2, .7, .1), .20, .035),
        (256, (.2, .7, .1), .20, .035),
        (256, (.2, .6, .2), .20, .035),
        (256, (.2, .6, .2), .12, .020),
        (256, (.2, .6, .2), .20, .018),
        (256, (.3, .5, .2), .12, .018),
        (256, (.2, .6, .2), .10, .010),
        (256, (.13, .67, .20), .12, .018),
    ]
    vals = []
    for i, w in enumerate(ws[:, 0]):
        net = Net.read(w)
        rows = []
        for steps, lam, temp, lr in configs:
            if not rows or steps != old:
                a = Learner(net,5508300+i,5508400+i,5508500+i,steps)
                old = steps
                scale = a.tau/.20
            RATES['P'] = lr
            a.tau = scale*temp
            rule = a.fit('P',lam=lam,marks=(64,144,256))
            rows.append(rule.score-a.base)
        print('pilot',i,'CPU',round(now(),2))
        vals.append(rows)
    for cfg, m in zip(configs,np.mean(vals,axis=0)):
        print(cfg,m.round(6),round(m@[.12,1.,.05],6))


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['tune']:
        tune()
    else:
        pilot(int(sys.argv[1]))
