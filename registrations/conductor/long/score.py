"""Long trajectories. Cluster uncertainty and simpler forecasts."""
from study import *
from paired_ci import Votes
def load(p):
    a=locked(p)
    keys=a['seeds'][a['mask']]
    assert all((p/f'{i}.npz').exists() for i in keys)
    rows=[dict(np.load(p/f'{s}.npz')) for s in keys]
    b={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_array_equal(b['seed'],keys)
    return a,b
def geo(w):
    z=w.reshape(-1,10)
    ix=(z[:,0]<0).astype(int)
    d=(z[:,6:8]-z[:,8:])*z[:,:2]
    S=d.sum(1)
    f=d[np.arange(len(d)),ix]/S
    assert ((f>0)&(f<1)&(S>0)).all()
    g=o.solve(z)
    th=c.pack(np.broadcast_to(z[:,None],(len(z),3,10)),8192)[0]
    A,B,l,t=c.coord(th)
    np.testing.assert_allclose(A/S,f)
    np.testing.assert_allclose(A+B,S)
    return {k:x.reshape(*w.shape[:-1],*x.shape[1:]) for k,x in
        dict(S=S,f=f,w=z,l=l,width=c.width(th),cut=t,exact=1.-g['first'],theta=th).items()}
def cv(x,y):
    u=np.concatenate((np.ones((len(x),1)),x),axis=1)
    out=np.zeros_like(y)
    folds=np.arange(len(x))%8
    for fold in np.unique(folds):
        i=folds==fold
        out[i]=u[i]@np.linalg.lstsq(u[~i],y[~i],rcond=None)[0]
    return out
def comp(x,y):
    return np.corrcoef(x.flatten(),y.flatten())[0,1]
def score(a,b,sims=20000):
    taps=a['taps']
    get=lambda t:list(taps).index(t)
    i,j,k,l,e=get(32768),get(STOP),get(139264),get(FORK),get(TOTAL)
    w0=a['init'][a['mask'],0]
    n=len(w0)
    ci=Votes(n,3330100,sims)
    print('trajectories',n,'of',len(a['seeds']),'valid',{k:int(v.sum()) for k,v in a.items() if k.endswith('valid')})
    print('all bad peak tie',np.nansum(b['bad']),np.nanmax(b['peak']),np.nanmax(b['tie']))
    init=geo(w0)
    p={};r={}
    for h,key in enumerate(LABELS):
        sl=slice(0,l+1) if h==2 else slice(l+1,None) if h>2 else slice(None)
        w=b['state'][:,sl,h,0]
        v=r[key]=geo(w)
        v.update(err=b['error'][:,sl,h],small=b['small'][:,sl,h])
        for u in ['full','nobend','linear']:
            tag=key+'_'+u+'_'
            if tag+'w' in a:
                name=key if u=='full' else u
                v=p[name]=geo(a[tag+'w'])
                v.update(err=a[tag+'error'],small=a[tag+'small'])
    N=r['N'];R=r['R'];F=r['F']
    P=p['N']
    def report(name,t):
        z=r[t] if name=='observed' else p[t]
        return np.stack([z['S'].mean(0),z['f'].std(0),z['err'].mean(0),z['small'][:,:,1].mean(0),z['small'][:,:,3].mean(0),z['width'].mean((0,2)),z['l'].mean((0,2))],1)
    print('N pooled S splitSD risk v2 d2 width lambda, observed then predicted')
    for t,x,y in zip(taps,report('observed','N'),report('predicted','N')):
        print(t,*(f'{a:.7g}' for a in [*x,*y]))
    for u,v in [('S',.045),('err',.16),('velocity',.23),('displacement',None),('stiffness',None)]:
        def part(row):
            return row[u] if u in row else row['small'][:,:,[['displacement','velocity','low','stiffness'].index(u)]].squeeze(-1)
        for name in ['N','linear','nobend']:
            ratio=ci.pool(part(p[name]))/ci.pool(part(N))
            ci.show(u+' AARB '+name,abs(1-ratio).mean(1),hi=v if name=='N' else None)
    def nmse(name,y,z,x=0,hi=None):
        return ci.ratio(name,(y-z)**2,(y-x)**2,hi=hi)
    for t in [j,e]:
        wt=N['w'][:,t]
        nmse('W '+str(taps[t]),wt,P['w'][:,t],w0,.035)
        for name in ['linear','nobend']:
            nmse('W '+name+' '+str(taps[t]),wt,p[name]['w'][:,t],w0)
        for u in ['l','width','S','f','theta']:
            z=N[u][:,t]
            nmse(u+' '+str(taps[t]),z,P[u][:,t],init[u])
    f=N['f'][:,-1];fp=P['f'][:,-1];f0=init['f']
    ci.mean('split absolute',abs(f-fp),hi=.08)
    nmse('split vs cut',f,fp,f0,.45)
    nmse('S vs no curvature',N['S'],P['S'],p['nobend']['S'],.4)
    for name in ['N','linear','nobend']:
        print(name,'r with split / S / R / lambda',*[round(comp(N[u][:,-1],p[name][u][:,-1]),6) for u in ['f','S','w','l']])
    print('corr cut split',comp(f0,f),'signed split',np.mean((fp>.5)==(f>.5)))
    for name,x in [('constant',np.empty((n,0))),('early split',f0[:,None]),('cut',init['theta'])]:
        for u in ['f','S','theta']:
            a0=init[u];y=N[u][:,e]
            fit=a0+cv(x,y-a0)
            nmse('vs cv '+name+' '+u,y,P[u][:,e],fit)
    print('Mean contrasts: R−N, F−N; risk as ratios; RMS distance, true and predicted')
    for h,t in enumerate(taps):
        line=[t]
        for name in ('R','F'):
            if name=='F' and h>l:continue
            for d in (r,p):
                B=d[name];A=d['N']
                line.extend([np.mean(B['S'][:,h]-A['S'][:,h]),np.mean(B['err'][:,h])/np.mean(A['err'][:,h]),np.sqrt(((B['w'][:,h]-A['w'][:,h])**2).mean())])
        print(' '.join(f'{v:.7g}' for v in line))
    for x,y,t,lo,hi in [('N','R',j,45,None),('N','F',j,18,None),('F','R',j,15,None),('R','N',i,8,None),('N','R',k,22,None),('N','R',e,-2.5,2.5)]:
        ci.mean('S '+x+'-'+y+' '+str(taps[t]),r[x]['S'][:,t]-r[y]['S'][:,t],lo,hi)
    for x,t,lo,hi in [('R',j,1.55,None),('F',j,1.19,None),('R',k,.88,1.12),('R',e,.90,1.10)]:
        ci.ratio('risk '+x+'/N '+str(taps[t]),r[x]['err'][:,t],N['err'][:,t],lo,hi)
    for t in [j,k,l,e]:
        names=['R','F'] if t<=l else ['R']
        delta=lambda z,u:np.stack([z[q][u][:,t]-z['N'][u][:,t] for q in names],1)
        w=delta(r,'w');wp=delta(p,'w')
        nmse('schedule W '+str(taps[t]),w,wp,0,.12 if t in [j,k] else None)
        for u in ['S','l','width','f','err']:
            nmse('schedule '+u+' '+str(taps[t]),delta(r,u),delta(p,u))
        print('per arm NMSE',np.mean((w-wp)**2,(0,2))/np.mean(w*w,(0,2)))
        print('per-weight signs',(np.sign(w)==np.sign(wp)).mean((0,2)))
    a0=N['w'][:,-1];b0=R['w'][:,-1]
    ci.show('RMS R-N',np.sqrt(ci.pool(((b0-a0)**2).mean(1))),lo=.09)
    h=a0*transform(b0[:,:2]/a0[:,:2])
    ci.show('gauge fraction',1-ci.pool(((h-b0)**2).mean(1))/ci.pool(((a0-b0)**2).mean(1)),lo=.60)
    for key,lo,hi in [('H',None,.40),('J',1.7,None),('M',.65,None)]:
        v=r[key]['w'][:,-1]
        ci.ratio(key+' squared to R',(v-b0)**2,(a0-b0)**2,lo,hi)
    for key in 'NRHJM':
        B=r[key];v=B['w'][:,-1];d=v-b0
        print('arm',key,'S risk width RMS to R, input, R, O, common, f delta, r displacement with R−N',
            *(f'{v:.7g}' for v in [B['S'][:,-1].mean(),B['err'][:,-1].mean(),B['width'][:,-1].mean(),*[np.sqrt(np.mean(v*v)) for v in (d,d[:,:2],d[:,2:6],d[:,6:],(d[:,6:8]+d[:,8:])/2)],np.sqrt(np.mean((B['f'][:,-1]-R['f'][:,-1])**2)),comp(v-a0,b0-a0) if key!='N' else 0.]))
    for t in [j,k,l]:
        d=R['w'][:,t]-N['w'][:,t]
        print('persistence of signs',taps[t],np.mean(np.sign(d)==np.sign(b0-a0)),comp(d,b0-a0))
    ci.tally()
if __name__=='__main__':
    a,b=load(OUT)
    score(a,b)
