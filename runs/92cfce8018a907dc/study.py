"""Freeze every forecast before opening any fresh truth. Replay forecasts on validation."""
import csv
import sys
from time import process_time, perf_counter

from control import *

KEYS=['base','j','s']
COLS=['key','setup','draw','truth','total','within','hvar','cov','bias','cmse','mvar','mcov','center','center2','vc','cy','doubt','hard_disagree']


def stats(y,m,d):
    n,r=y.shape
    # Unbiased conditional covariance, no leakage from estimated context means.
    p=y.mean(1)
    dy=y-p[:,None]
    delta=d.mean(1)
    hd=d-delta[:,None]
    v=(dy*dy).sum(1)/(r-1)
    vd=(hd*hd).sum(1)/(r-1)
    c=(dy*hd).sum(1)/(r-1)
    cov=c.mean()
    vi=v.mean()
    gamma=vd.mean()
    total=p.var(ddof=1)+vi*(1-1/r)
    mcov=((p-p.mean())*(m-m.mean())).sum()/(n-1)
    bias=(m-p).mean()
    # Direct checks under the full law including the centering operation.
    center2=delta.var(ddof=1)-gamma/r
    vc=delta.var(ddof=1)+gamma*(1-1/r)
    cy=((p-p.mean())*(delta-delta.mean())).sum()/(n-1)+(1-1/r)*cov
    return [p.mean(),total,vi,gamma,cov,bias,((m-p)**2).mean()-vi/r,
            m.var(ddof=1),mcov,delta.mean(),center2,vc,cy,
            np.mean((c<0)&(v>0)),np.mean((m[:,None]+d>=.5)!=y)]


def main(phase,where,quick=False):
    start=process_time()
    t=perf_counter()
    path=DIR/where
    jobs=list(cases())
    if quick:
        jobs=[(0,0,1),(0,0,2),(2,J,0),(5,7,2)]
    save=phase=='lock'
    seal=path/'seal.tsv'
    if not save:
        sealed={tuple(map(int,row[:3])):row[3] for row in csv.reader(seal.open(),delimiter='\t')}
        assert list(sealed)==jobs
    with (seal if save else path/'moments.tsv').open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        if not save:
            writer.writerow(KEYS+COLS)
        for i,job in enumerate(jobs):
            w,other,c,z=inputs(*job)
            predicted,h=packed(w,other,c,z)
            if save:
                writer.writerow([*job,h])
            else:
                assert h==sealed[job],(job,h,sealed[job])
                pred,lab=panel(w,c.inputs(z))
                assert (lab==c.y[:,None]).all()
                y=(pred==lab).astype(float)
                for key,(price,m,d) in predicted.items():
                    writer.writerow([*job,key,*price,*stats(y,m,d)])
            if i%10==0 or i+1==len(jobs):
                f.flush()
                print(phase,i+1,'of',len(jobs),'CPU %.2f wall %.2f'%(process_time()-start,perf_counter()-t),flush=True)
            del predicted
    print(phase,hashlib.sha256((seal if save else path/'moments.tsv').read_bytes()).hexdigest())


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],len(sys.argv)>3)
