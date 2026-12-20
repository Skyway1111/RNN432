"""CPU differentiable reference is independent of CUDA path algebra and class masks."""
from arms import *

def reference(w,x,j):
    u=th.tensor(w,dtype=th.double,requires_grad=True)
    aa=u[:16].detach().clone().requires_grad_()
    x=x.double()
    prior=x[:,:9].amax(1)
    y=x.sort(dim=1,stable=True).indices[:,-2]
    h=th.zeros(B,16,dtype=th.double)
    for t in range(10):
        a=aa if t==9 else u[:16]
        h=th.relu(h@u[16:272].reshape(16,16).T+x[:,t,None]*a)
    z=h@u[272:].reshape(10,16).T
    ce=th.nn.functional.cross_entropy(z,y,reduction='none')
    def grad(loss):
        g,b=th.autograd.grad(loss.mean(),(u,aa),retain_graph=True)
        return th.cat((g[:16]+b,g[16:])).detach(),b
    base,last=grad(ce)
    H=x[:,9]>prior
    I=y==9
    near=H & (x[:,9]-prior<=.1)
    won=z.argmax(1)==9
    masks=[H,H.roll(512),near,H & ~near,H & ~won,H & won,x.argmax(1)==8,H,th.ones_like(H)]
    out={0:base}
    for code,mask in enumerate(masks,1):
        a=base.clone()
        k=(400 if code==8 else 416)+j
        a[k]=grad(ce*(~mask))[0][k]
        out[code]=a
    out[11]=base.clone()
    out[11][j]=last[j]
    out[12]=base.clone()
    out[12][j]-=last[j]
    binary=th.nn.functional.binary_cross_entropy_with_logits(
        z[:,9]-th.logsumexp(z[:,:9],dim=1),I.double(),reduction='none')
    out[13]=grad(ce-H*binary)[0]
    out[14]=grad(ce*(~H))[0]
    out[15]=grad(ce*(~H.roll(512)))[0]
    for k,f in ((20,I*False),(21,I),(22,I.roll(512)),(23,~I),(24,I),(25,I.roll(512))):
        out[k]=grad(ce*f)[0]
    traces=th.stack([grad(ce*mask)[0][416+j] for mask in
                     (near&won,near&~won,H&~near,I,~H&~I)])
    summary=th.cat((traces,last[j:j+1],base[j:j+1]-last[j:j+1]))
    return out,summary

def check(age,key,arr):
    n=len(arr)
    native=Trainer(n)
    native.reset(arr,age,key)
    native.advance(1)
    x=native.x.cpu()
    j=address(arr[:,0].astype(float))[0]
    refs=[reference(w,x[i],j[i]) for i,w in enumerate(arr[:,0])]
    for names in (NAMES,SPECIAL):
        c=Fork(n,names)
        c.reset(arr,age,key)
        raw=c.raw(native.x).cpu().numpy()
        trace=c.trace.mean(1).cpu().numpy()
        z=c.w.cpu().numpy()
        errs=[]
        traceerr=[]
        for i in range(n):
            base,tr=refs[i]
            traceerr.append(np.max(abs(trace[i,:7]-tr.numpy())))
            edited=reference(z[i,1],x[i],j[i])[0] if names==SPECIAL else base
            for a,name in enumerate(names):
                code=MODE[name]
                ref=base[0] if not a else edited[code]
                if 20<=code<=23:
                    ref=base[0]+(ref-base[code])
                err=raw[i,a]-ref.numpy()
                errs.append([np.max(abs(err)),np.linalg.norm(err)/max(np.linalg.norm(ref.numpy()),1e-20)])
        print('age',age,names[1],'independent gradient n',len(errs),
              'median/max absolute & relative',np.median(errs,0),np.max(errs,0),'trace max',max(traceerr))
        assert np.median(errs,0)[1]<2e-5 and np.max(errs,0)[1]<.1
        c.advance(1)
        np.testing.assert_array_equal(native.x.cpu().numpy(),c.x.cpu().numpy())
        got=c.state()
        # Rebuild the general optimizer on independent flat parameters with copied moments.
        maxerr=0.
        for i in range(n):
            g=th.tensor(raw[i])
            d=th.tensor(z[i].copy(),requires_grad=True)
            opt=th.optim.AdamW([d],lr=rate(age),weight_decay=.001,foreach=False)
            opt.state[d]=dict(step=th.tensor(float(age)),exp_avg=th.tensor(arr[i,1]).expand_as(d).clone(),
                              exp_avg_sq=th.tensor(arr[i,2]).expand_as(d).clone())
            d.grad=g
            opt.step()
            after=d.detach().numpy()
            if names==NAMES:
                for name in ('Q','D','G','Pm'):
                    after[names.index(name)]=got[i,names.index(name),0]
            else:
                after[1:,416+j[i]]=got[i,1:,0,416+j[i]]
                after[6:8]=got[i,6:8,0]
            maxerr=max(maxerr,np.max(abs(got[i,:,0]-after)))
        print('stock optimizer standard routes max weight error',maxerr)
        assert maxerr<1e-5
        ref=native.state()[:,0]
        print('native max state differences',np.max(abs(got[:,0]-ref),axis=(0,2)))
        np.testing.assert_allclose(got[:,0],ref,atol=2e-6,rtol=5e-6)
        c.reset(arr,age,key)
        c.advance(128)
        if names==NAMES:
            frames=c.run(arr,age,key,(0,1,8,128))
            print('matched max',frames['err'].max((0,1,2)),'missing',frames['zeros'].sum())
            assert frames['err'][...,:2].max()<2e-6
            v=frames['w'][:,-1,0]
            p=frames['path'][:,-1]
            actual=c.selected(gpu(v)).double().cpu().numpy()
            rebuild=frames['base'][:,-1]+np.c_[p[:,:5].sum(1)+p[:,7],p[:,5:7].sum(1)+p[:,8]]
            print('reconstructed native O9,a max difference',abs(actual-rebuild).max())
            # Separate repeated FP32 weight rounding from missing gradient components.
            c.reset(arr,age,key)
            loss=th.zeros((n,2),device='cuda',dtype=th.double)
            current=c.selected(c.w[:,0]).double()
            for t in range(128):
                before=current
                c.advance(1)
                current=c.selected(c.w[:,0]).double()
                decay,alpha,inv=c.rates[age+t]
                dm=c.selected(c.m[:,0])
                dv=c.selected(c.v[:,0])
                step=alpha*dm/(dv.sqrt()*inv+1e-8)
                loss.mul_(decay).add_(current-(decay*before-step.double()))
            np.testing.assert_array_equal(current.cpu().numpy(),actual)
            corrected=actual-rebuild-loss.cpu().numpy()
            print('FP32 explicit accumulated residual, after correction',loss.abs().max().item(),abs(corrected).max())
            assert abs(corrected).max()<1e-5
        else:
            print('special matched max',c.err.max().item())
            assert c.err.max().item()<2e-5
    usage()

if __name__=='__main__':
    age=131072
    dev=sys.argv[1]=='dev'
    arr=read(('dev' if dev else 'base')+'0_131072')['s']
    check(age,DEV+370 if dev else START+7300,arr[:5 if dev else 12])
