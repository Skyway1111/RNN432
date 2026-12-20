"""Regenerate the statistical tables from committed evidence without new reference draws."""
import attribution
import contrast
import fourth
import integrated
import live_whole
import margins
import score
import shared
import zeros
from bench import HOME, NHALF, np, ndtr

d=dict(np.load(HOME/'summary.npz'))
c=d['c']
u=ndtr(-c[...,5:2:-1])
mass=-np.diff(np.concatenate([u,np.zeros_like(u[...,:1])],axis=-1),axis=-1)/u[...,:1]
d['ref']=(d['count'].astype(float).mean(-2)/NHALF*mass[:,:,None,None]).sum(-1)
d['c']=np.repeat(c[:,:,None],2,axis=2)
score.analyse(d)
attribution.analyze()
contrast.info(HOME)
contrast.clock_summary(np.load(HOME/'timed.npy'))
margins.report(**dict(np.load(HOME/'margins.npz')))
zeros.report(np.load(HOME/'zeros.npy'))
integrated.report(np.load(HOME/'integrated.npz')['values'])
live_whole.score(HOME)
shared.report_prices(np.load(HOME/'prices.npy'),HOME)
fourth.report(HOME)
