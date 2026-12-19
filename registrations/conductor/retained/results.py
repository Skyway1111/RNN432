"""Paired whole-start ratios for the connection response study."""
from study import *
from paired_ci import Votes
PRED=['full','diagonal','uniform','scalar','symmetry','frozen']
ARMS='AHLJDQVC'
def take(s,d,n):
    f=dict(np.load(name('f',s,d,n)))
    v=dict(np.load(name('o',s,d,n)))
    assert f['seed']==v['seed']==s
    a=stats(f,v['obs'],v['func'])
    z=v['other']
    a['pool']=(z[:,:,0,0,f['site']]-z[:,:,1,0,f['site']])/(2*EPS)
    assert np.max(abs(a['pool'][0,:2]))<1e-12
    np.testing.assert_array_equal(a['pool'][0,2:],a['obs'][3,4:6])
    a['fallback']=float(f['pred'][0,5,4,f['site']]<=1e-9)
    return a
def collect():
    assert lock('f')==(TEST/'lock').read_text().strip()
    print('forecast lock',lock('f'),'outcome',lock('o'),flush=True)
    z=merge([merge([take(s,d,n) for s in KEYS]) for d,n in DIMS])
    np.savez_compressed(ROOT/'compact.npz',**z)
    return z
def cv(x,y):
    v=np.zeros_like(y)
    ind=np.arange(len(x))
    for k in range(8):
        test=ind%8==k;train=~test
        A=x[train];b=y[train]
        mean=A.mean(0);sd=A.std(0).clip(1e-10)
        X=(A-mean)/sd;v[test]=b.mean()+((x[test]-mean)/sd)@np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@(b-b.mean()))
    return v
def assess(z):
    n=len(KEYS)
    ci=Votes(n,3459005)
    ok=[]
    sq=np.square
    for index,(d,length) in enumerate(DIMS):
        print('=== shape',d,length,'param',d*(1+d+length),'===',flush=True)
        full=(d,length)==(16,10)
        a={k:v[index] for k,v in z.items()}
        lead=f'{d}.{length} '
        y=a['obs']
        pr=a['model']
        alpha=a['pen']
        def positive(v):return v>1.e-9
        def nmse(label,y,p,null=0,lo=None,hi=None):
            return ci.ratio(lead+label,sq(y-p),sq(y-null),lo,hi)
        def test(label,x,l=None,h=None):
            return ci.mean(lead+label,x,l,h)
        def div(label,x,y,l=None,h=None):
            return ci.ratio(lead+label,x,y,l,h)
        print('alpha',np.quantile(alpha,[0,.25,.5,.75,1]),'degenerate',sum(a['fallback']),'n clip',(a['cap']>37).sum())
        test('alpha < .001',alpha<.001,.12 if d==2 else None)
        print('target response in units of initial total edit, order',ARMS)
        for i,t in enumerate(STOPS):
            print(t,'means',np.round(y[:,i].mean(0),5),'pred',np.round(pr[:,0,i].mean(0),5))
        for i in (4,5,6):
            t=str(STOPS[i])
            Y=y[:,i];F=pr[:,:,i]
            A,H,L,J,D,Q,V,C=Y.T
            late=full and i>=5
            test(t+' H-L',H-L,.35 if late else None)
            test(t+' H>L',positive(H-L),.8 if late else .56 if i==5 else None)
            test(t+' J positive',positive(J),.7 if late else None)
            test(t+' D-Q',D-Q,.045 if full and i==5 else None)
            test(t+' D>Q',positive(D-Q),.75 if full and i==5 else None)
            test(t+' D positive',positive(D),.75 if full and i==5 else None)
            test(t+' V-C',V-C,(.04 if i==5 else 0) if late else None)
            valid=alpha>1e-9
            rv=valid&(y[:,0,6]<-1e-9)&positive(V)
            rc=valid&(y[:,0,7]<-1e-9)&positive(C)
            test(t+' V reversal',rv,.68 if full and i==5 else None)
            test(t+' C reversal',rc,None,.35 if full and i==5 else None)
            if i==5:ok.append(rv)
            for label,arm in [('A',0),('direct',slice(4)),('J',3),('indirect',slice(4,6)),('reversal',slice(6,8))]:
                r=Y[:,arm];p=F[:,0,arm]
                base=F[:,:,arm]
                ratios=sq(base-r[:,None]).reshape(n,len(PRED),-1).mean((0,2))/sq(r).mean()
                limit=None
                if late and label=='direct':limit=.12 if i==5 else .22
                if full and i==5 and label=='indirect':limit=.55
                nmse(t+' '+label+'/zero',r,p,hi=limit)
                print(t,label,'vs zero',PRED,ratios.round(5))
                if i==5 and label=='direct':
                    for j,c in [(1,.35),(2,None),(3,.7),(4,None),(5,None)]:
                        nmse(t+' direct/'+PRED[j],r,p,F[:,j,arm],hi=c if full else None)
            const=(A.sum()-A)/(n-1)
            nmse(t+' A/LOO mean',A,F[:,0,0],const,hi=.7 if full and i==5 else None)
            # Diagnostic regression fits on the other seven groups of starts only.
            W,m,v,Hii,Gii,S=a['feat'][:,:,0].T
            features={'weight':np.stack([W,abs(W)],1),'optimizer':np.stack([W,abs(W),m,np.log(S)],1),
                      'first':np.log1p(S*S*Hii)[:,None],'cheap':np.column_stack([W,abs(W),m,np.log(S),np.log1p(Hii),Gii,np.log1p(S*S*Hii)])}
            print(t,'A vs out-of-fold alternatives',[(lab,round(sq(A-F[:,0,0]).sum()/sq(A-cv(x,A)).sum(),5)) for lab,x in features.items()])
            norm=a['norm'][:,i]
            div(t+' vector/zero',a['resid'][:,0,i],norm,.4 if full and i==6 else None)
            print('vector/zero',PRED,(a['resid'][:,:,i].sum((0,2))/norm.sum()).round(6))
            for lab,case in [('primary',slice(4)),('special',slice(4,8))]:
                true=a['func'][:,i-3,case,0]
                old=a['func'][:,0,case,0]
                pred=a['forecast'][:,0,i,case]
                check=full and i==5 and lab=='primary'
                div(t+' KL/first '+lab,true,old,.008 if check else None,.7 if check else None)
                div(t+' KL/forecast '+lab,true,pred,6. if check else None)
            print('decisions',t,'disagree',a['func'][:,i-3,:,1].mean(0).round(6),'accuracy absolute diff',abs(a['func'][:,i-3,:,2]).mean(0).round(6))
            w=np.sqrt(1+alpha**2)
            for arm,r,p in [('V',V,D),('C',C,Q)]:
                nmse(t+' '+arm+' by superposition',r,(p-alpha*A)/w)
            u=a['pool'][:,i-3]
            for lab,contrast in [('reset',u[:,0]-u[:,1]),('keep',u[:,2]-u[:,3])]:
                div(t+' '+lab+' D-Q retained',contrast,D-Q,.55 if full and i==5 and lab=='reset' else None,.45 if full and i==5 and lab=='keep' else None)
            print(t,'pool D Q reset then keep',u.mean(0).round(6))
        dy=y[:,:,4]-y[:,:,5]
        test('1 D-Q mean',dy[:,1],-.01 if full else None,.01 if full else None)
        early=ci.pool(dy[:,3]);late=ci.pool(dy[:,5])
        ci.show(lead+'16 |D-Q| / 256',abs(early/late),hi=.7 if full else None)
        print('forecast signs by row -- score at V, C, alpha positive',np.sum(pr[:,0,5,6:8]>1.e-9,0),np.sum(alpha>1e-9))
        print('worst D-Q starts',a['seed'][np.argsort(dy[:,5])[:5]])
    for i,(d,k) in enumerate(DIMS[:-1]):
        ci.mean(f'V reversal vs {d}.{k}',ok[-1].astype(float)-ok[i],(.15,.08,None,None)[i])
    ci.tally()
if __name__=='__main__':
    if 'check' in sys.argv:
        # Test table operations on the pilot only.
        zz=[]
        for d,n in DIMS:
            rows=[]
            for i in range(10):
                sub=d if d in [2,4] else 16;sn=2 if d==2 else 3 if d==4 else 10
                a=dict(np.load(DEV/f'{sub}_{sn}_{2304000+i}.npz'))
                r=stats(a,a['obs'])
                r['pool']=r['obs'][3:,4:].copy()
                r['fallback']=0.
                rows.append(r)
            zz.append(merge([rows[j%10] for j in range(len(KEYS))]))
        assess(merge(zz))
    else:
        assess(collect() if 'score' not in sys.argv else dict(np.load(ROOT/'compact.npz')))
