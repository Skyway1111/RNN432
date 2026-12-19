from position_signal import *

codes=np.arange(5)
block=np.s_[:,2:7]
@cache
def boot(n):
    r=np.random.default_rng(866799).integers(n,size=(20000,n))
    return np.vstack([np.ones(n),[np.bincount(k,minlength=n) for k in r]])/n
def avg(x):
    return boot(len(x))@x.reshape(len(x),-1).mean(1)
def text(v):
    lo,hi=np.quantile(v[1:],[.025,.975])
    return f'{v[0]:.5f}[{lo:.5f},{hi:.5f}]'
def band(x):return text(avg(x))
def match(x):
    return x[:,codes,codes]
def off(x):
    return (x.sum(-1)-match(x))/4
def leaders(x):
    # Zero at a phase boundary that forces a tie, fractional credit for tied maxima.
    top=x==x.max(2,keepdims=True)
    return match(top)/top.sum(2)
def split(tab,k,j):
    return tab[k][:,2:7,j,:5]
def hit(x,y):
    return .5+.5*np.sign(x)*np.sign(y)
def pos(x,y):
    return hit(x,y).mean(-1)
def scores(group,tag):
    b,a,r,v=read(group)
    sw=np.load(folder/f'{tag}-swap.npz')['weights']
    if tag=='held':
        for k,u in v.items():
            h=sha256(u.tobytes()).hexdigest()
            assert h in (folder/'forecast.txt').read_text()
        assert sha256(sw.tobytes()).hexdigest() in (folder/'swap.txt').read_text()
    z=dict(np.load(folder/f'{tag}-eval.npz'))
    print('All trajectories, 95% start bootstrap, 20000 resamples. No exclusions.')
    print('Training ages',ages,'erasures from 1024',after,'n',len(group))
    mid=ages.index(1024)
    nr=ages.index(512)
    tests=[]
    def test(name,x,bound):
        bnd=bound if isinstance(bound,tuple) else (bound,np.inf)
        val=avg(x)
        low,high=np.quantile(val[1:],[.025,.975])
        tests.append((name,bound,text(val),'PASS' if low>bnd[0] and high<bnd[1] else 'MISS'))
    def data(item,after_,t):
        return split(z,('again_' if after_ else 'train_')+item,(after if after_ else ages).index(t))
    def training(item,t=1024):return data(item,False,t)
    for name in ('freq','response'):
        x=training(name)
        test('P1 '+name+' on',match(x),.55)
        test('P1 '+name+' peak',leaders(x),.90)
    for name in ('gated','raw'):test('P1 '+name,leaders(training(name)),.80)
    test('P1 power fall',match(training('freq')-training('freq',2048)),.10)
    test('P1 group gain',match(training('group',2048)-training('group')),.025)
    for k,grid in [('train_',ages),('again_',after)]:
        for i,t in enumerate(grid):
            print(k,t,'matched mean; off; peak; N; I')
            for j in ('freq','response','strength','gated','raw','group','binary','wrong','margin','align'):
                x=split(z,k+j,i)
                u=z[k+j][:,:2,i,:5]
                print(j,*map(band,(match(x),off(x),leaders(x),u[:,0],u[:,1])))
            for j in ('energy','reffect','loss','acc','strict','tie','gate0'):
                q=z[k+j][:,:,i]
                print(j,'K N I B',*map(band,(q[:,2:7],q[:,0],q[:,1],q[:,7])))
            if t in (64,256,512,1024,2048):
                h=z[k+'win'][:,:,i]
                for u in (0,1):
                    m=h[:,2:7]!=h[:,u:u+1]
                    print('K vs',names[u],'changed',band(m),'gain given changed',
                         text(avg(match(split(z,k+'group',i))-z[k+'group'][:,u,i,:5])/avg(m)))
        print('K rows, grouped by trained phase, columns frequencies then group accuracy')
        for j in ('freq','response','raw','gated','group'):
            print(j,np.round(z[k+j][:,2:7,grid.index(1024),:5].mean(0),4))
    def move(x,key,sl=slice(16,272)):
        w=x[:,:,sl]
        u=w[:,2:7]
        return {'KI':u-w[:,1:2],'KN':u-w[:,:1],'KK':u-np.roll(u,-2,axis=1),
                'BI':w[:,7:]-w[:,1:2],'BN':w[:,7:]-w[:,:1],'N':w[:,0:1]-v['init'][:,None,sl]}[key]
    for key in ('KI','KN','KK','BI','BN','N'):
        for j,t in enumerate(ages):
            u={k:w[:,:,j] for k,w in v.items() if k!='init'}
            u.update(init16=sw[:,0,:,0],early=sw[:,0,:,1],exchanged=sw[:,1,:,(0 if t<128 else (1 if t<512 else (2 if t<1024 else 3)))])
            y=move(a[:,:,j],key)
            if key=='N':u.pop('exchanged')
            if t not in (128,512,1024):u.pop('exchanged',None)
            est={k:move(w,key) for k,w in u.items()}
            correct={k:pos(y,w) for k,w in est.items()}
            print('R sign',key,t,*(k+' '+band(q) for k,q in correct.items()))
            if key=='KI' and t in (512,1024):
                test(f'P2 {key} {t}',correct['soft'],.83 if t==512 else .70)
                baselines=({'native':.04,'noiseless':.03} if t==512 else {'early':.1,'fixed':.09,'simple':.05,'linear':.005})
                for cand,limit in baselines.items():test('P2 gain vs '+cand,correct['soft']-correct[cand],limit)
            if t==1024:
                if key=='KK':test('P2 KK',correct['soft'],.71)
                if key=='BI':test('P2 BI',correct['soft'],.66)
                for k,w in est.items():
                    norm=avg(y*y)
                    sel=np.argsort(abs(w),axis=2)[:,:,-16:]
                    ix=lambda x:np.take_along_axis(x,sel,axis=2)
                    print('weight',key,k,'top16 signs',band(hit(ix(y),ix(w))),'true energy',text(avg(ix(y)**2)/norm/16),
                          'relative mse',text(avg((y-w)**2)/norm),'cos',text(avg(y*w)/np.sqrt(norm*avg(w*w))))
                print('all layers',key,*[band(hit(move(a[:,:,j],key,q),move(u['soft'],key,q))) for q in (slice(16),slice(16,272),slice(272,None))])
    freq_tests(group,b,a,v,z,sw,test)
    cross=z['cross_freq']
    for k,name in enumerate(BODIES):
        x=cross[:,k]
        print('cross',name,'own, other, peak, other peak, energy',*map(band,(match(x),match(np.roll(x,2,axis=1)),
              leaders(x),leaders(np.roll(x,2,axis=1)),z['cross_energy'][:,k])))
    rec=np.concatenate([leaders(cross[:,1]),leaders(np.roll(cross[:,2],2,axis=1))],axis=1)
    def dif(x):return match(x)-match(np.roll(x,2,axis=1))
    test('P3 R donor peak',rec,.85)
    test('P3 R donor strength',.5*(dif(cross[:,1])-dif(cross[:,2])),.4)
    for t,goal in [(64,.065),(256,.04),(1024,(-.035,.035))]:
        u=data('group',True,t)
        test('P3 trained vs off '+str(t),match(u)-off(u),goal)
    test('P3 trained vs N64',match(data('group',True,64))-z['again_group'][:,0,after.index(64),:5],.02)
    test('P3 power256',match(data('freq',True,256)),.45)
    test('P3 power1024',match(data('freq',True,1024)),.25)
    a=z['again_acc'][:,:,after.index(256)]
    test('P3 cost256',a[:,:1]-a[:,2:7],.015)
    for result in tests:print('primary',*result)
    print('pass',sum(t[-1]=='PASS' for t in tests),'of',len(tests))
def inferred_table(theta):
    def f(p):
        w=field.unpack(p,16,10)
        q,energy,gated=inferred(w)
        signal,_,_=inferred(w,True)
        return dict(pred=q,gated=gated,raw=spectral(w.Wh)[1:],half=signal)
    return table(theta,f)

def baseline(x,y):
    # leave one initialization out, one global slope and intercept
    xc,yc=x-.2,y-.2
    xx=(xc*xc).reshape(len(x),-1).sum(1)
    xy=(xc*yc).reshape(len(x),-1).sum(1)
    m=(xy.sum()-xy)/np.maximum(1e-15,xx.sum()-xx)
    return .2+xc*m.reshape(-1,*([1]*(x.ndim-1)))

def freq_tests(group,b,a,v,z,sw,test):
    seqs=np.stack([[power(k)/10 for k in c] for c in b])
    np.testing.assert_allclose(seqs.sum(2),1.,atol=1e-12)
    base=inferred_table(v['init'])
    for t in (512,1024,2048):
        j=ages.index(t)
        src={k:w[:,2:,j] for k,w in v.items() if k!='init'}
        if t!=2048:src['exchanged']=sw[:,1,2:,(2 if t==512 else 3)]
        models={k:inferred_table(w) for k,w in src.items()}
        same=inferred_table(a[:,2:,j])
        for name,sel in [('B',slice(5,6)),('K',slice(5))]:
            y=z['train_freq'][:,2:,j][:,sel]
            pred={k:w['pred'][:,sel] for k,w in models.items()}
            pred.update(teacher=seqs[:,sel],initial=np.broadcast_to(base['pred'][:,None,:],y.shape),
                        uniform=.2+np.zeros_like(y),
                        loo=(y.sum(0)-y)/(len(y)-1),fitted=baseline(seqs[:,sel],y),
                        calibrated=baseline(pred['soft'],y),
                        from_final=same['pred'][:,sel],half_final=same['half'][:,sel],
                        half=models['soft']['half'][:,sel])
            mse={k:((x-y)**2).mean((1,2)) for k,x in pred.items()}
            top=y.argmax(2)
            for k,x in pred.items():
                g=(x==x.max(2,keepdims=True))
                peak=np.take_along_axis(g,top[...,None],axis=2).squeeze(2)/g.sum(2)
                q='RMS '+text(np.sqrt(avg(mse[k])))+' peak '+band(peak)
                print('lag',name,t,k,q,'gain soft',band(mse[k]-mse['soft']))
            for k,w in {**models,'final':same}.items():
                print('phase',name,t,k,'raw/gated agreement',*[band((w[q][:,sel].argmax(2)==top)) for q in ('raw','gated')])
            if t==1024 and name=='B':
                for k in ('teacher','exchanged'):test('P2 B power mse vs '+k,mse[k]-mse['soft'],0.)
                for i,s in enumerate(group):
                    print('B row',s,*[''.join('+' if c>0 else '-' for c in b[i,-1])],*[
                        np.round(x[i,0],3) for x in (pred['teacher'],pred['soft'],pred['exchanged'],y)])
if __name__=='__main__':
    tag=sys.argv[1]
    scores(dict(dev=dev,held=held)[tag],tag)
