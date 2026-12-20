"""Crossed-error gradients, independently evaluated as stopped score cotangents."""
from stress import *
from az import zoo

def tensors(w,x):
    net=zoo.initialize(DEV+399).double()
    th.nn.utils.vector_to_parameters(th.tensor(w,dtype=th.double),net.parameters())
    _,h=net[0](x[:,:,None])
    z=net[1](h[0])
    def grad(loss):
        pieces=th.autograd.grad(loss,tuple(net.parameters()),retain_graph=True)
        return th.cat([p.reshape(-1) for p in pieces])
    return z,grad

def independent(w,changed,x,shift=0):
    x=x.double()
    y=x.sort(dim=1,stable=True).indices[:,-2]
    I=y==9
    C=~I
    Z,N=tensors(w,x)
    z,A=tensors(changed,x)
    F=th.nn.functional
    def ce(z):
        return F.cross_entropy(z,y,reduction='none')
    def binary(z):
        return F.binary_cross_entropy_with_logits(z[:,9]-z[:,:9].logsumexp(1),I.double(),reduction='none')
    def err(z):
        return (z.detach().softmax(1)-F.one_hot(y,10))*C[:,None]
    def choice(mask):
        return A((ce(z)*mask).mean())+N((ce(Z)*(~mask)).mean())
    cn=N(ce(Z).mean())
    full=A(ce(z).mean())
    i=choice(I)
    last=A((ce(z)*I).mean())
    liveE=last+N((Z*err(z)).sum()/B)
    liveJ=last+A((z*err(Z)).sum()/B)
    b=N((ce(Z)-binary(Z)).mean())+A(binary(z).mean())
    e=i+(full-b)
    a,r,o=full.split((16,256,160))
    aa,rr,oo=i.split((16,256,160))
    return th.stack((cn,full,i,choice(I.roll(512)),i,i,cn,liveE,liveJ,b,e,
                     i*.99+.01*full,i*.9+.1*full,i if shift%10!=9 else full,
                     th.cat([aa,rr,o]),th.cat([a,r,oo]),th.cat([aa,r,oo]),
                     last,i*.91+.09*full,cn)).numpy()

def validate(dev):
    n=6
    if dev:
        s=read('dev0_131072')['s'][:n]
        j=address(s[:,0].astype(float))[0]
        key=DEV+600
    else:
        a=read('locked')
        s=a['s'][:n]
        j=a['j'][:n]
        key=START+7400
    c=Stress(n,NAMES)
    c.reset(s,AGE,key,j)
    x=th.randn(n,B,10,device='cuda')
    w=c.w.cpu().numpy()
    # Give all nonzero arms the same edit for the one-step reference.
    c.w[:,5].copy_(c.w[:,1])
    for t in (0,9):
        c.t.fill_(AGE+t)
        g=c.gradients(x).cpu().numpy()
        ref=np.stack([independent(w[i,0],w[i,1],x[i].cpu(),t) for i in range(n)])
        err=np.linalg.norm(g-ref,axis=2)/np.maximum(1e-12,np.linalg.norm(ref,axis=2))
        print('gradient at',t,'n',err.size,'median/max relative',np.median(err),err.max(),
              'abs',abs(g-ref).max(),'worst',np.unravel_index(err.argmax(),err.shape))
        assert np.median(err)<1e-4 and err.max()<.03
    obs=c.path0(s,j,key+1)
    assert np.isfinite(obs['w']).all()
    assert obs['err'].max()<1e-4
    prev=Fork(n,('N','full','zero','last','shift','other','lastM','shiftM','lastCE','shiftCE'))
    orig=prev.run(s,AGE,key+1,(0,1,8,32,128,512))
    if np.array_equal(j,address(s[:,0].astype(float))[0]):
        np.testing.assert_array_equal(obs['w'][:,:,[0,1,2,3,17,19]],orig['w'][:,:,[0,1,3,4,8,2]])
        print('native, full, I, shifted, I-only, no feedback exact across kernels')
    print('physical constraint max error',obs['err'].max())
    usage()

if __name__=='__main__':
    validate(sys.argv[1]=='dev')
