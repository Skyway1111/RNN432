"""All public training ages. One paired perturbation per seed, descriptive only."""
from time import perf_counter,process_time
import csv
import sys
from projection import unit,fix
from study import stats
from transfer import rotate
from control import *

AGES=[0]+[2**k for k in range(20,31)]


def trial(w,c,z,e):
    x=c.inputs(z)
    Y=np.equal(*panel(w,x)).astype(float)
    a,b,r,_=anchor(w,c)
    m,d=linear(a,b,z,.5,c.y<r)
    q=stats(Y,m,d)
    s=stats(Y,*signsplit(w,c,z,.5))
    alt=fix(z,e,unit(b))
    y2=np.equal(*panel(w,c.inputs(alt)))
    u=Y.mean(1,keepdims=True)
    cv=((Y-u)*y2).sum(1).mean()/(z.shape[1]-1)
    cc=Context(*(np.repeat(v,z.shape[1],axis=0) for v in c))
    dd=rotate(w,cc,z.reshape(-1,7)).reshape(Y.shape)
    gain=q[2]-(Y-dd).var(1,ddof=1).mean()
    return [*q[:5],*s[3:5],cv,gain,np.sum(norm(b)==0),np.sum(a==0)]


def main(where,quick=False):
    start=process_time(); t=perf_counter()
    with np.load(DATA/'checkpoints.npz') as bank,(DIR/where/'ages.tsv').open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(['b','age','s','acc','total','var','vh','cov','vs','cs','ceiling','rank','flat','ties'])
        for b in range(1 if quick else 5):
            noise=rng(5619200+b).standard_normal(432)
            r=rng(5619300+b)
            c=contexts(r.standard_normal((1024,10)))
            z,e=r.standard_normal((2,c.n,16,7))
            for age in ([0,2**30] if quick else AGES):
                w=np.concatenate([bank[f's{b}.{age}.{k}'].ravel() for k in ['Wi','Wh','Wo']])
                if age==2**30:
                    np.testing.assert_array_equal(w,W[b+1])
                for s,scale in enumerate(SCALES):
                    writer.writerow([b,age,s,*trial(w+scale*noise,c,z,e)])
            print(b,'CPU %.2f wall %.2f'%(process_time()-start,perf_counter()-t),flush=True)


if __name__=='__main__':
    main(sys.argv[1],len(sys.argv)>2)
