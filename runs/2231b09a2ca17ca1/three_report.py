"""Sign symmetry at length three and prospects for the hidden-to-readout map."""
from three import *
from paired import Table,signs


def report(repeat):
    z=load(ROOT/('three_repeat.npz' if repeat else 'three_primary.npz'))
    f=load(ROOT/'three_pred.npz')
    n=len(z['seeds'])
    np.testing.assert_array_equal(f['seeds'][:n],z['seeds'])
    np.testing.assert_array_equal(z['arms'],ARMS)
    print('Median',n,'repeat',repeat,'arms',*ARMS)
    t=Table(n,BOOT+20)
    pol=np.sign(f['w0'][:n,:4])
    def delta(x,a,b):return x[:,ARMS.index(a)]-x[:,ARMS.index(b)]
    for k,step in enumerate(STOPS):
        w=z['state'][:,k,:,0]
        v=z['state'][:,k,:,2]
        q=z['hit'][:,k]
        print('hit',step,q.mean(0).round(6))
        for a,b in [('A','B'),('DA','DB'),('AD','BD'),('C','H'),('C','N'),('C','D')]:
            name=f'{a}−{b} {step} '
            t.add(name+'hit',delta(q,a,b))
            if a=='A':t.add(name+'absolute gap',abs(delta(q,a,b)),.02 if step==4096 else -np.inf)
            for field_name,x in [('signed O norm',receiver(w)),('signed log v',powers(v))]:
                primary=step==512 and a=='DA'
                y=pol*delta(x,a,b)
                lo=.004 if primary and field_name=='signed log v' else -np.inf
                hi=0 if primary and field_name=='signed O norm' else np.inf
                t.add(name+field_name,y,lo,hi)
                if primary and field_name=='signed log v':
                    t.add('DA−DB minus AD−BD signed log v',y-pol*delta(x,'AD','BD'),0)
        if step>512:continue
        W=f['state'][:n,k,:,0]
        for a,b in [('A','B'),('DA','DB'),('AD','BD')]:
            for key,fn in [('a',lambda w:w[...,:4]),('R',lambda w:w[...,4:20]),('O',lambda w:w[...,20:]),('norm',receiver)]:
                d=delta(fn(w),a,b)
                u=fn(W)
                pred=u[:,0]-u[:,1]
                scalar=u[:,2]-u[:,3]
                prim=step==512 and a=='DA'
                lo=.70 if prim and key=='O' else .65 if prim and key=='norm' else .58 if step==512 and a=='A' and key=='O' else -np.inf
                name=f'{a}−{b} {step} {key} '
                t.add(name+'pred sign',signs(pred,d),lo)
                t.ratio(name+'relative MSE',(d-pred)**2,d*d)
                t.ratio(name+'MSE vs scalar',(d-pred)**2,(d-scalar)**2,upper=1 if prim and key=='O' else np.inf)
                if key=='norm':
                    t.add(name+'−polarity sign',signs(-pol,d))
                    t.add(name+'advantage over −polarity',signs(pred,d)-signs(-pol,d),.08 if prim else -np.inf)
                    if prim:
                        print('columns Wi0 positively aligned with forecast norm vs naive decrease, counts')
                        unexpected=pred*pol>0
                        print(int(unexpected.sum()),'of',pred.size)
                        t.ratio('correct sign among forecast reversals',unexpected*signs(pred,d),unexpected)
                        for idx in np.argsort(-(pred*pol).ravel())[:4]:
                            i,j=np.unravel_index(idx,pred.shape)
                            print('seed unit polarity predicted observed',z['seeds'][i],j,pol[i,j],round(pred[i,j],6),round(d[i,j],6))
    t.report()
    gap=delta(z['hit'][:,-1],'A','B')
    print('terminal extremes',int(z['seeds'][gap.argmin()]),gap.min(),int(z['seeds'][gap.argmax()]),gap.max())
    if repeat:
        primary=load(ROOT/'three_primary.npz')
        t.add('terminal A−B sign reproducibility',signs(gap,delta(primary['hit'][:n,-1],'A','B')))
        t.report()


if __name__=='__main__':
    report(False)
    report(True)
