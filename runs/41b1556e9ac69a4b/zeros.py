"""Evaluation only. Restore individual components of the projected terminal state."""
from margins import *

KINDS=('projected','positive part','true zeros','true active','shifted zero mask','shifted active mask')
def trial(w,c,g,sham):
    ctx=c[None]
    x=inputs(ctx,np.full((1,3),REPS,np.int32),g).reshape(21,REPS,7)
    seq,y,_,end,pos=reconstruct(c,x)
    h=np.zeros((21*REPS,16))
    A,R,O=w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)
    for a in seq.reshape(-1,10).T:
        h=np.maximum(0,h@R.T+a[:,None]*A)
    actual=h.reshape(21,REPS,16)
    truth=actual@O.T
    correct=truth.argmax(-1)==y[:,None]
    _,_,_,_,coef=paired(w,ctx,True,False)
    original=terminal(coef,*basis(c,x,end,pos,False),pos)
    on=actual>0
    shifted=np.roll(on,sham.integers(1,16),axis=2)
    mass=np.tile(masses(ctx)[0,0],7)
    def rate(a): return mass@a.mean(1)
    def energy(z): return rate(((z-z.mean(2,keepdims=True))**2).sum(2))
    out=[]
    original_logits=original@O.T
    for h in (original,np.maximum(original,0),np.where(on,original,0),np.where(on,actual,original),
              np.where(shifted,original,actual),np.where(shifted,actual,original)):
        logits=h@O.T
        hit=logits.argmax(-1)==y[:,None]
        d=hit.astype(int)-correct
        mse=np.prod([rate(v) for v in np.split(d,2,axis=1)])
        out.append([rate(hit&~correct),rate(~hit&correct),rate(d),mse,energy(logits-original_logits),
                    energy(logits-truth),rate(on.mean(2))])
    return np.array(out)

def run(check=False):
    original=np.load(HOME/'margins.npz')['acc'][:,1,:2]
    start=time.perf_counter()
    values=[]
    for b,j,s,w,c in cases():
        if j>=JTEST: continue
        g=rng(5456000+b,j,s)
        sham=rng(5458400+b,j,s)
        for ctx in c[:2 if check else NCTX]:
            a=trial(w,ctx,g,sham)
            np.testing.assert_allclose(a[0,:2],original[len(values)],rtol=1e-6,atol=1e-10)
            values.append(a)
        if check: print('zero oracle replayed first two',values[0][0]);return
        if j==JTEST-1 and s: print('zeros',NETS[b],len(values),round(time.perf_counter()-start,2))
    a=np.stack(values).reshape(6,JTEST,2,NCTX,len(KINDS),-1).mean(3)
    np.save(TMP/'zeros.npy',a)
    report(a)

def report(a):
    print('Diagnostic on the same 6193152 decisions. Zero / active restoration gives the indicated units their actual values. Shams roll the selected mask by a random nonzero offset per context. Number restored matched, energy unmatched.')
    print('FP, FN, signed error, cross-half conditional MSE, mean centered logit squared edit and remaining error, active fraction, FP+FN / original with marginal 95% within-base direction bootstrap.')
    for s,sigma in enumerate(SCALES):
        v=a[:,:,s]
        mean=v.mean((0,1))
        boot=rng(5458500+s).multinomial(JTEST,np.full(JTEST,1./JTEST),size=(20000,6)).reshape(20000,-1)
        fps=boot@v[...,:2].sum(-1).reshape(6*JTEST,-1)
        for k,name in enumerate(KINDS):
            print(sigma,name,fmt(np.r_[mean[k],mean[k,:2].sum()/mean[0,:2].sum(),
                                       np.quantile(fps[:,k]/fps[:,0],[.025,.975])]))

if __name__=='__main__':run(len(sys.argv)>1)
