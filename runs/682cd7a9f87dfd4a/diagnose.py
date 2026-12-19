"""Dry-run reports with synthetic arrays; no suffix outcomes."""
from contextlib import redirect_stdout
from io import StringIO

from report import *


def smoke():
    rng = np.random.default_rng(DEV+333)
    n = 32
    cut = dict(forecast=rng.normal(size=(n,len(FIELDS))),terms=rng.normal(size=(n,6,9)),
               row=rng.normal(size=(n,16)),col=rng.normal(size=(n,16)),sites=rng.integers(16,size=(n,2)))
    def fake(arms):
        return dict(scores=rng.normal(size=(n,len(arms),len(FID))),history=rng.normal(size=(n,len(arms),8)),
                    log=rng.normal(size=(n,len(arms),15)),Nlog=rng.normal(size=(n,8,15)))
    b = Draws(n,100)
    a,r,v = Table(fake(ARMS),ARMS,b),Table(fake(LATE),LATE,b),Table(fake(REPEAT),REPEAT,b)
    a.data['graft'] = rng.normal(size=(n,4,len(SHIFTS),len(PAIR)))
    extra = fake(range(8))
    extra['credit'] = rng.normal(size=(n,20,8))
    extra['err'] = np.zeros((n,20))
    for i,name in enumerate(('U','V')):
        extra['log'][:,6+i] = np.roll(v.data['log'][:,REPEAT.index(name)].reshape(-1,8,15),-1,1).reshape(-1,15)
    out = StringIO()
    with redirect_stdout(out):
        forecasts(cut,a)
        a.effects()
        patches(a)
        a.means('development')
        a.trajectory(ACTIVE)
        release(a,r)
        repeat(a,v)
        moments(v,extra)
        integrated(a,rng.normal(size=(n,5,2,12)))
        individual(cut,a,r)
    print('synthetic dry run, every report stage, lines',len(out.getvalue().splitlines()))


if __name__=='__main__':
    smoke()
