"""Archive the data available at the stop and reproduce the partial descriptive contrasts."""
import sys
import numpy as np
from train import ROOT, WORK, R, STEP, END, load, rng
from collect import DEV, HELD, CUT
from risk import digest

N=57
M=28
LOCK='9cf1b4f100e9c8d4490563e8254d5129598d0ebd3ef8dc042bf0ed1e69f322ee'
VIRTUAL='50e4edd94651a2b60cf5f143798a7115aeb251abd2ec95598d4e2d9c50b8e662'
METHODS=('size','lag','scalar','gradient','power','rate','rate_all','amplitude','local','unsigned','pressure','adapt')
FILE=ROOT/'observations.npz'

def archive():
    p=dict(np.load(WORK/'lock.npz'))
    assert digest(p)==LOCK
    vt={str(i):np.load(WORK/f'v{i:03d}.npy')[:,0,R] for i in HELD}
    assert digest(vt)==VIRTUAL
    z=dict(selected=p['selected'],first=p['first'],dev=np.stack([load(i)[-1,0] for i in DEV]),
           virtual=np.stack([v[-1] for v in vt.values()]))
    for arm,ids in [('prefix',HELD),('normal',range(N)),('floor',p['selected'][:M+1,0]),('sham',p['selected'][:M,0])]:
        rows=[]
        for j,i in enumerate(ids):
            with np.load(WORK/f'{arm}{i:03d}.npz') as a:
                h=a['h']
                if arm=='prefix':
                    np.testing.assert_array_equal(a['first'],p['first'][i])
                else:
                    np.testing.assert_array_equal(h[0],z['prefix'][i,-1])
                    if arm in ('floor','sham'):
                        assert int(a['k'])==p['selected'][j,1 if arm=='floor' else 2]
                rows.append((h[::32],a['first'],str(a['pcg']),a['stats'].sum(0,dtype=float)))
        z[arm]=np.stack([v[0] for v in rows])
        z[arm+'first']=np.stack([v[1] for v in rows])
        if arm=='normal':
            z['normalstats']=np.stack([v[3] for v in rows])
        if arm=='floor': streams=[v[2] for v in rows]
        if arm=='sham': assert [v[2] for v in rows]==streams[:M]
    for t in (0,8192,CUT):
        z[f'age{t}']=np.stack([p[f't{t}_{k}'][:N] for k in METHODS])
    np.savez_compressed(FILE,**z)

def report():
    z=dict(np.load(FILE))
    rng0=rng(5676000)
    def boot(n):
        return rng0.multinomial(n,np.full(n,1./n),size=20000).astype(float)
    weights={n:boot(n) for n in [N,M]}
    def ci(a,b=None):
        a=np.asarray(a,dtype=float)
        b=np.ones_like(a) if b is None else np.asarray(b,dtype=float)
        w=weights.setdefault(len(a),boot(len(a))) if len(a) not in weights else weights[len(a)]
        num=w@a
        den=w@b
        lo,hi=np.quantile(num[den>0]/den[den>0],[.025,.975])
        return '%.7g [%.7g, %.7g]'%(a.sum()/b.sum(),lo,hi)
    print('Saved acquisition. Descriptive paired start bootstrap 95%, 20000 PCG64(5676000), conditional on truncated sample and calibrated predictors.')
    print('Forecast lock',LOCK,'B128 forecast lock',VIRTUAL)
    y=z['normal'][:,-1,0,R].astype(float)
    for group,vals in [('development',z['dev'][:,R].astype(float)),('ordinary',y)]:
        ex=vals<-3
        E=vals**2
        print(group,'models, events, entries, fraction, energy, median within learner, min R',
              len(vals),ex.any(1).sum(),ex.sum(),ex.mean(),(E*ex).sum()/E.sum(),
              np.median((E*ex).sum(1)/E.sum(1)),vals.min())
    ex=y<-3
    E=y*y
    a=z['prefix'][:N,-1,0,:16]
    w=z['normal'][:,-1,0,:16]
    diag=np.eye(16,dtype=bool).ravel()
    f=z['normalfirst']
    cut=z['prefix'][:N,-1,0,R].astype(float)
    print('Tail fraction',ci(ex.mean(1)),'tail energy',ci((E*ex).sum(1),E.sum(1)))
    print('Off diagonal energy share',(E*ex*~diag).sum()/(E*ex).sum())
    print('Largest single learner share of tail energy',np.max((E*ex).sum(1))/(E*ex).sum())
    print('All prefix first breaches and models',np.count_nonzero(z['first']),np.any(z['first']>0,1).sum())
    for t in (8192,16384,24576,32768):
        passed=(f>0)&(f<=t)
        print('Through',t,'all ever, still extreme at end, final R energy fraction',passed.sum(),(passed&ex).sum(),(E*ex*passed).sum()/(E*ex).sum())
    for age,matrix in [('cut',a),('final',w)]:
        src=matrix.argmax(1)[:,None]==(np.arange(256)%16)
        print(age,'max input sender, count and energy', (src&ex).sum(),(E*ex*src).sum()/(E*ex).sum())
    print('B128 W0 most negative site / source matches',
          np.sum(z['virtual'][:N].argmin(1)==y.argmin(1)),np.sum(z['virtual'][:N].argmin(1)%16==y.argmin(1)%16))
    for t in (0,8192,CUT):
        ok=(f==0)|(f>t)
        print('Age',t,'never crossed',ok.sum(),'new endpoints',(ok&ex).sum())
        labels=np.stack([y,np.maximum(0,-3-y),ex],axis=-1)
        err={}
        for key,p in zip(METHODS,z[f'age{t}']):
            err[key]=(((p-labels)**2)*ok[...,None]).sum(1)
            print('%11s'%key,'SSE R, excess, endpoint indicator',*['%.7g'%u for u in err[key].sum(0)])
        for col in (0,1):
            print('pressure / rate SSE',ci(err['pressure'][:,col],err['rate'][:,col]))
    print('Raw ordinary extremes. i row column first Rcut Rfinal sqrt(vcut) sqrt(vfinal) fraction positive g since cut')
    for i,k in zip(*np.where(ex)):
        v=np.sqrt(z['normal'][i,[0,-1],2,16+k])
        print(i,*divmod(k,16),f[i,k],cut[i,k],y[i,k],*v,z['normalstats'][i,6,k]/(END-CUT))
    i,k,m=z['selected'][:M].T
    j=np.arange(M)
    F=z['floor'][:M,-1,0,R][j,k].astype(float)
    S=z['sham'][:M,-1,0,R][j,k].astype(float)
    delta=F-S
    gap=np.abs(z['prefix'][i,-1,0,16+k]-z['prefix'][i,-1,0,16+m])
    print('Descending risk first',M,'pairs. Target R floor, sham means',F.mean(),S.mean(),'difference',ci(delta),
          'positive',np.sum(delta>0),'endpoint below -3',np.sum(F<-3),np.sum(S<-3))
    print('Median cutoff gap',np.median(gap),'within .25 n and mean effect',np.sum(gap<=.25),delta[gap<=.25].mean())
    done=i<N
    ordinary=y[i[done],k[done]]
    print('Ordinary complete in risk subset',done.sum(),'floor minus ordinary',ci(F[done]-ordinary))
    print('Pairs i k sham Rcut_k Rcut_sham Rfloor_k Rsham_k Rnatural_k (nan if unavailable)')
    for row,u,v,s,q in zip(i,k,m,F,S):
        print(row,u,v,*z['prefix'][row,-1,0,[16+u,16+v]],s,q,y[row,u] if row<N else np.nan)
if __name__=='__main__':
    if 'extra' in sys.argv:
        from collect import acquire
        i,k,_=np.load(WORK/'lock.npz')['selected'][M]
        acquire(int(i),'floor',int(k))
        sys.exit(0)
    if 'save' in sys.argv: archive()
    report()
