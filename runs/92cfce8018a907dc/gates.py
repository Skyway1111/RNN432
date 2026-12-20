"""Follow-up diagnostic: Which groups of frozen recurrent gates cost accuracy?"""
import csv
import sys
from math import comb
from time import process_time,perf_counter
from control import *

LABELS=('leaders','fourth','fifth','rest')


def anchors(c,z):
    m=np.argmax(z,2)
    nr=np.indices(m.shape)
    t=F(z.max(2))**7
    q=c.p[:,None]*((np.floor(4*t)+.5)/4)**(1/7)
    x=np.empty((*z.shape[:2],10))
    x.fill(0.)
    x[c.i[:,None,None],np.arange(z.shape[1])[:,None],c.top[:,None,:]]=c.v[:,None,:]
    x[c.i[:,None,None],np.arange(z.shape[1])[:,None],c.free[:,None,:]]=Q(.5*q)[:,:,None]
    x[*nr,c.free[c.i[:,None],m]]=Q(q)
    return x


def paths(w,c,z,mode):
    n,r=z.shape[:2]
    x=c.inputs(z)
    xi=x.reshape(-1,10)
    y=np.repeat(c.y,r)
    pred,lab=panel(w,x)
    assert np.array_equal(y,lab.ravel())
    Y=(pred.ravel()==y)
    if mode=='A':
        a,b,rival,route=anchor(w,c)
        route=np.repeat(route,r,axis=0)
    else:
        x0=anchors(c,z)
        a,_,rival,route=score(w,x0.reshape(-1,10),y,True)
    # A controlled modification of the forward pass with all rivals live.
    group=np.full(xi.shape,3,dtype=np.uint8)
    order=np.argsort(-xi,axis=1)
    i=np.arange(n*r)
    group[i[:,None],order[:,:3]]=0
    group[i,order[:,3]]=1
    group[i,order[:,4]]=2
    wi,R,O=unpack(w)
    add=xi.T[:,:,None]*wi
    def run(mask):
        live=(1<<group)&mask!=0
        state=np.zeros((len(i),16))
        flips=np.empty_like(route)
        for t in range(10):
            p=state@R.T+add[t]
            active=p>0
            if mask==15:
                flips[:,t,:]=active!=route[:,t,:]
            state=p*np.where(live[:,t,None],active,route[:,t,:])
        result=(state@O.T).argmax(1)
        if mask==15:
            np.testing.assert_array_equal(result,pred.ravel())
        diff=(result==y).astype(float)-Y
        return diff.reshape(n,r),flips

    losses=np.empty((16,2))
    for mask in range(16):
        v,flips=run(mask)
        losses[mask]=np.mean(v*v),v.var(1,ddof=1).mean()
    out={}
    for k,label in enumerate(LABELS):
        out['flips_'+label]=flips[group==k].mean()
    for j,prefix in enumerate(('raw','within')):
        d=losses[:,j]
        out[prefix]=d[0]
        part=0.
        for k,label in enumerate(LABELS):
            effect=sum((d[m]-d[m+(1<<k)])/(4*comb(3,m.bit_count())) for m in range(16) if not (m>>k)&1)
            out[prefix+'_'+label]=effect
            out[prefix+'_alone_'+label]=d[0]-d[1<<k]
            out[prefix+'_last_'+label]=d[15-(1<<k)]
            part+=effect
        np.testing.assert_allclose(part,d[0],atol=1e-12)
    return out


def main(where,pilot=False,quick=False):
    jobs=list(cases())
    if pilot:
        jobs=[(0,1,2),(5,7,2)]
    elif quick:
        jobs=[(0,0,1),(0,0,2),(2,J,0),(5,7,2)]
    p=DIR/where/('gatespilot.tsv' if pilot else 'gates.tsv')
    start=process_time();t=perf_counter()
    with p.open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        for i,(b,j,s) in enumerate(jobs):
            w=weights(b,j,SCALES[s],pilot)
            r=rng([(5616100 if pilot else 5616200)+b,j])
            c=contexts(r.standard_normal((256,10)))
            z=r.standard_normal((256,16,7))
            row={mode+'_'+k:v for mode in ('A','R28') for k,v in paths(w,c,z,mode).items()}
            if not i:
                writer.writerow(['b','j','s',*row])
            writer.writerow([b,j,s,*row.values()])
            if i%20==0 or i+1==len(jobs):
                print('gates',i+1,'of',len(jobs),'CPU %.2f wall %.2f'%(process_time()-start,perf_counter()-t),flush=True)
    print(hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2]=='pilot',sys.argv[2]=='quick')
