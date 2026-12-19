from pulse_probability import *
from functools import cache
@cache
def resampling(n):
    z=np.random.default_rng(867850).integers(n,size=(20000,n))
    return np.vstack([np.ones(n),[np.bincount(v,minlength=n) for v in z]])/n
def avg(x):
    return resampling(len(x))@x.reshape(len(x),-1).mean(1)
def band(v):
    lo,hi=np.quantile(v[1:],[.025,.975])
    return f'{v[0]:.6g}[{lo:.6g},{hi:.6g}]'
checks=[]
def check(name,x,bound):
    a,b=bound if isinstance(bound,tuple) else (bound,np.inf)
    l,h=np.quantile(x[1:],[.025,.975])
    checks.append((name,bound,band(x),'PASS' if l>a and h<b else 'MISS'))
def pair(s,size,dev):
    if dev:
        f=dict(np.load(outdir/f'test{s}_{size[0]}.npz'))
        state=np.load(datafile(s,size))['states'][ages.index(AGE)]
        return f,state,f['a']
    return (dict(np.load(file(s,size,'model'))),np.load(file(s,size,'state'))['state'],
            np.load(file(s,size,'trial'))['actual'])
def observe(s,size,dev):
    f,state,a=pair(s,size,dev)
    lam=f['lam'].clip(0);Q=f['Q'];sc=f['sc'];rates=f['eta']
    d,n=size;sl=slice(d,d*(d+1))
    assert np.isfinite(a).all() and (lam*rates.max()).max()<38
    # Natural gradient using independently integrated labels
    g=natural_gradient(field.unpack(state[0],d,n),panel(n,867820,16)[0])
    snapshot=np.stack([lam*rates[0],(state[1]*sc)@Q,f['grad'],(g*sc)@Q,f['noise'],lam/1024])
    out={'estimate':snapshot}
    for i,r in enumerate(RATE):
        p=f['pred'][i]
        # controls using other-rate shape, no relaxation, correctly scaled first step
        p=np.concatenate([p,f['pred'][1-i,:1]*(r/RATE[1-i]),np.broadcast_to(p[0,0],p[:1].shape)])
        rv=(a[:,3*i+1]-a[:,3*i])
        e=(rv/sc)@Q
        v=p@Q
        out[f'{i}flips']=np.stack([crossing(e),crossing(v[0])])
        out[f'{i}top']=np.stack([np.sign(y[0,0]*y[:,0]) for y in (e,v[0])])
        out[f'{i}first']=np.array([np.linalg.norm(e[0]-v[0,0]),np.linalg.norm(e[0])])
        pp=(p*sc)[:,:,sl]
        vv=rv[:,sl]
        out[f'{i}sse']=np.sum((pp-vv)**2,2)
        out[f'{i}norm']=np.sum(vv**2,1)
        out[f'{i}hit']=(.5+.5*np.sign(pp)*np.sign(vv)).mean(2)
        out[f'{i}ties']=(vv==0).mean(1)
        out[f'{i}weighted']=np.sum((v-e)**2*lam,2)
        out[f'{i}W']=np.sum(e**2*lam,1)
        out[f'{i}toptr']=e[:,0]
        out[f'{i}toppred']=v[0,:,0]
    for i,r,B in [(0,1.,1024),(1,.5,1024),(2,1.,256),(3,1.,4096)]:
        k=[0,3,6,8][i]
        z=(a[:,k+(2 if k<6 else 1)]-a[:,k])/sc
        e=z@Q
        v=variance(lam,rates*r)
        const=variance(np.full_like(lam,lam.mean()),rates*r)
        no=variance(lam*0,rates*r)
        # stationarity with Fisher covariance has a nonsingular λ→0 limit
        eq=19*rates[0]*r/(B*(19-.5*lam*rates[0]*r))
        eq=np.broadcast_to(eq*(lam>1.e-12),v.shape)
        C=f['noise']*1024/B
        columns=[e**2,2*v*C,2*v*lam/B,2*no*C,2*const*C,eq]
        if B==1024:
            signal=((a[:,k+1]-a[:,k])/sc)@Q
            h=pulse(lam,rates*r)[:,0]**2
            columns.extend([signal**2,2*h*C,2*h*lam/B])
        for mode,q in [('H',lam),('P',1.)]:
            out[f'{i}var{mode}']=np.stack([(y*q).sum(1) for y in columns])
    x=batch_panel(size,867900,4096)
    if dev:
        methods=None
        z,ij=predict(s,size,True)
        names=tuple(add(*features(f,state,size,x)[1:],dict(np.load(outdir/f'fit{d}.npz'))))
    else:
        arc=np.load(file(s,size,'odds'))
        names=tuple(str(z) for z in arc['methods'])
        z=arc['probs'];ij=arc['ij'].astype(int)
    q=decisions(a,size,x,ij)
    out['loss']=score(dict(zip(names,z.astype(float))),q)
    out['events']=q.mean((0,1))
    out['extra']=(q[...,1]&~q[...,0]).mean((0,1))
    for name in ['known','stationary','scaled','normfit']:
        # Calibration histograms over both streams
        ps=z[names.index(name)].astype(float)
        vals=[]
        for prob,y in zip(ps,[q[...,0].mean(0),np.logical_xor(q[0,...,0],q[1,...,0])]):
            bins=np.minimum(19,(prob*20).astype(int)).ravel()
            vals.append(np.stack([np.bincount(bins,weights=v.ravel(),minlength=20) for v in [np.ones_like(y),prob,y]]))
        out['cal'+name]=np.stack(vals)
    return out,names
def collect(seeds,size,dev):
    tic=process_time()
    rows=[]
    for s in seeds:
        row,names=observe(s,size,dev)
        rows.append(row)
        if len(rows)%16==0:print('scored',size,s,process_time()-tic,flush=True)
    table={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    if not dev:np.savez(outdir/f'values{size[0]}.npz',names=names,**table)
    return table,names
def stationary_score(z,size):
    a,u,g,h,c,t=z['estimate'].transpose(1,0,2)
    U,G,C=analytic(a,c)
    F,Fg,Fc=analytic(a,t)
    print('P1',size,'max a',a.max())
    for lo,hi in [(0,1.e-3),(.001,.1),(.1,38),(.1,1),(1,5),(5,38)]:
        M=(a>=lo)&(a<hi)
        if not M.any():continue
        su=lambda v:avg((v*M).sum(1))
        b=su(u*u)
        val=su(g*h)
        def cosine(k,l):return su(u*k)/np.sqrt(np.maximum(0,b*l))
        with np.errstate(invalid='ignore',divide='ignore'):
            measured=cosine(.5*(g+h),val)
            expect=su(C)/np.sqrt(su(U)*su(G))
            r=b/su(U)
            q=val/su(G)
            t1=cosine(g,su(g*g));t2=cosine(h,su(h*h))
            err=su((g+.5*a*u)*(h+.5*a*u))/val
            estimated=su(.5*a*c)/val
            print('bin',lo,hi,'count',M.sum(),'U G /pred',band(r),band(q),'cos',band(measured),'expect',band(expect),'raw',band(t1),band(t2))
            print('U G /Fisher',band(b/su(F)),band(val/su(Fg)),'C/F',band(su(c)/su(t)),'error vs zero and predicted',band(err),band(estimated))
        if size[0]==16 and lo==.1 and hi==38:
            check('P1 U',r,(.72,1.30));check('P1 G',q,(.62,1.40))
            check('P1 cos negative',-measured,0.)
            check('P1 cos calibration',measured-expect,(-.15,.15))
        if size[0]==16 and lo==0:
            for nm,v in [('cross',measured),('raw1',t1),('raw2',t2)]:check('P1 slow cos '+nm,v,.8)
            check('P1 slow U',r,6.)
def pulses(z,size):
    d,n=size
    print('P2',size,'GGN none uniform diagonal scalar overdamped rate-swap frozen')
    hit=lambda v,y:.5+.5*np.sign(v)*np.sign(y)
    fl=[]
    for i,r in enumerate(RATE):
        print('rate',r,'first relative residual',band(avg(z[f'{i}first'][:,0])/avg(z[f'{i}first'][:,1])))
        for start,end in [(2,8),(2,16),(2,32),(17,64)]:
            sl=slice(start-1,end)
            signs=z[f'{i}hit'][:,:,sl].mean(-1)
            vv=z[f'{i}norm'][:,sl].mean(-1)
            err=z[f'{i}sse'][:,:,sl].mean(-1)
            wh=z[f'{i}W'][:,sl].mean(-1)
            we=z[f'{i}weighted'][:,:,sl].mean(-1)
            print('time',start,end,'ties',avg(z[f'{i}ties'][:,sl])[0],'sign',signs.mean(0).round(4))
            print('R relSSE',(err.mean(0)/vv.mean()).round(4),'H relSSE',(we.mean(0)/wh.mean()).round(4))
            if end==16:
                se=avg(err[:,0])/avg(vv)
                if i==0:
                    check(f'P2 sign d{d}',avg(signs[:,0]),{2:.70,4:.80,16:.85}[d])
                    if d==16:
                        for k,t,l in [(1,.15,'none'),(2,.055,'uniform'),(3,.07,'diagonal')]:
                            check('P2 vs '+l,avg(signs[:,0]-signs[:,k]),t)
                    if d>2:check(f'P2 sse d{d}',-se,-(.25 if d==16 else .45))
                    keep=se
                if i==1 and d==16:
                    check('P2 half SSE',-se,-.17)
                    check('P2 half vs full',avg(signs[:,0]-signs[:,6]),.07)
        obs,pr=z[f'{i}top'].transpose(1,0,2)
        maj=np.sign(obs.sum(0)-obs)
        times_=z[f'{i}flips'][:,:,0]
        clock=np.median(np.array([np.delete(times_[:,0],j) for j in range(len(z['estimate']))]),axis=1)
        fl.append(times_);mae=np.abs(times_[:,0]-times_[:,1])
        S=slice(1,16)
        ratehit=avg(hit(obs[:,S],pr[:,S]))
        ctrl=avg(hit(obs[:,S],maj[:,S]))
        print('top first crossing actual predicted',times_.mean(0),'mae',band(avg(mae)),'exact',band(avg(mae==0)),'within one',band(avg(mae<=1)))
        print('t3 control within 1',band(avg(abs(times_[:,0]-3)<=1)),'other median',band(avg(abs(times_[:,0]-clock)<=1)),'exact other',band(avg(times_[:,0]==clock)))
        print('observed times',np.bincount(times_[:,0]),'predicted',np.bincount(times_[:,1]))
        print('top sign t2..16',band(ratehit),'LOO majority',band(ctrl),'advantage',band(ratehit-ctrl))
        for name,x in [('pred',pr),('control',maj)]:print('t2..16',name,hit(obs[:,S],x[:,S]).mean(0).round(3))
        if d==16:
            check(f'P2 within1 rate{r}',avg(mae<=1),.77)
            if i==0:
                check('P2 top signs',ratehit,.77);check('P2 top vs LOO',ratehit-ctrl,.07)
    lag=fl[1]-fl[0]
    print('delay observed forecast',band(avg(lag[:,0])),band(avg(lag[:,1])))
    if d==16:
        check('P2 delay',avg(lag[:,0]),.7)
        check('P2 delay error',avg(lag[:,0]-lag[:,1]),(-.5,.5))
    return keep
def variations(z,size):
    print('P3',size,'columns mean actual, actual/forecast GGN residual, GGN Fisher, no feedback, trace scalar, stationary Fisher. Last two: pulse vs C, Fisher only at 1024.')
    for i,label in enumerate(['1024','1024_half','256','4096']):
        for m in ['P','H']:
            w=z[f'{i}var{m}']
            for l,h in [(0,8),(8,16),(16,64)]:
                a=w[:,:,l:h].mean(2)
                b=a.mean(0)
                print(label,m,l+1,h,round(b[0],9),np.round(b[0]/b[1:6],4),np.round(b[6]/b[7:],4) if len(b)>6 else '')
            if size[0]==16:check(f'P3 {label} {m}',avg(a[:,0])/avg(a[:,1]),(.7,1.35))
    for k in [0,1,2]:
        red=1-avg(z['1varH'][:,k,16:])/avg(z['0varH'][:,k,16:])
        print('output reduction',k,band(red))
        if k<2 and size[0]==16:check(f'P3 reduction {k}',red,.30)
def choices(z,names,size):
    print('P4',size,'events pair change rival wins ties and nonpair change')
    print(np.column_stack([times,z['events'].mean(0),z['extra'].mean(0)]))
    loss=z['loss']
    print('pred observed Brier any Brier disagreement pred observed Brier')
    for k,u in zip(names,loss.mean(0)):
        print(k,u.mean(0).round(7),'crossing Brier',u[:,2].round(6))
    def metric(k,j=2):
        return avg(loss[:,names.index(k),:,j])
    st=metric('stationary')
    kn=metric('known')
    if size[0]==16:
        for k,t in [('gap',.005),('normfit',.005),('copyfit',.002),('no-delay',.002)]:
            check('P4 stationary vs '+k,metric(k)-st,t)
        check('P4 shared vs iid',metric('iid',6)-metric('stationary',6),.005)
        check('P4 stationary disagree',metric('stationary',4)-metric('stationary',5),(-.025,.025))
        check('P4 known',-kn,-.080)
        check('P4 known vs stationary',st-kn,.018)
        check('P4 known vs fixed',metric('fixed')-kn,.012)
        check('P4 known vs stat any',metric('stationary',3)-metric('known',3),.010)
        for k,j in [('crossing',0),('disagree',4)]:check('P4 known '+k,metric('known',j)-metric('known',j+1),(-.025,.025))
        for k in ['empirical','scaled']:check('P4 known vs '+k,metric(k)-kn,(-.002,.002))
    if size[0]==4:check('P4 small known vs stationary',st-kn,.001)
    for method in ['known','stationary','scaled','normfit']:
        print('calibration',method)
        for j,b in enumerate(z['cal'+method].sum(0)):
            mass,p,y=b
            good=mass>0
            print('event',j,'ECE',abs(y-p).sum()/mass.sum(),'bin mass',mass.astype(int))
            print('mean pred actual',np.round(np.stack([p[good],y[good]])/mass[good],4))
def main(mode):
    global checks
    costs={}
    for size in sizes[::-1]:
        if mode=='read':
            z=dict(np.load(outdir/f'values{size[0]}.npz'))
            names=tuple(z.pop('names'))
        else:
            z,names=collect(cohort[:3] if mode=='dev' else group,size,mode=='dev')
        stationary_score(z,size)
        costs[size[0]]=pulses(z,size)
        variations(z,size)
        choices(z,names,size)
    check('P2 SSE d2 vs d4',costs[2]-costs[4],0.)
    print('checks',len(checks),'passed',sum(q[-1]=='PASS' for q in checks))
    for row in checks:print('primary',*row)
if __name__=='__main__':main(sys.argv[1])
