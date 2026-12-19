"""Held-stream replay in reverse order, and stock Torch checks on acquired models."""
from cohort import *
from train import Chain,init,resources,policy
from check import oracle,reference


def replay(kind,steps):
    arms=SETS[PLAN.index(kind)]
    chain=Chain(GROUP,tuple(reversed(arms)))
    src=load(file(kind,0))
    chain.start(init(INIT,GROUP),0,TRAIN,panel(0))
    grid=[t for t in TICKS if t<=steps]
    out=chain.frames(grid,[t for t in MARKS if t<=steps])
    for k in ('w','stats','snap'):
        np.testing.assert_array_equal(out[k][:,::-1],src[k][:,:,:out[k].shape[2]])
    np.testing.assert_array_equal(out['x'],src['x'][:,:len(grid)])
    print(kind,'reverse-order paired replay across',len(arms),'arms, through',steps,'exact',digest(out['state']))
    raw=chain.x.cpu().numpy()
    coin=chain.coin.cpu().numpy()
    for i,mask in enumerate(src['mask']):
        for j,key in enumerate(chain.draws[chain.raw:],chain.raw):
            np.testing.assert_array_equal(raw[i,j],reference(raw[i,0],key,coin[i],mask))
            np.testing.assert_array_equal(raw[i,0],reference(raw[i,j],key,coin[i],mask))
    print(kind,'held mate and inverse against stable sort, anchors',GROUP*512)
    gm,gv=[x.cpu().numpy() for x in chain.gradients()]
    # Re-evaluate the last inputs at the current W, using stock CPU autograd and labels.
    rel=[]
    for i in (0,17,49):
        for j,arm in enumerate(chain.arms):
            m,v,_=policy(arm)
            def standard(name):
                a=raw[i,2 if name=='U' else 0]
                b=raw[i,chain.draws.index(name)]
                return oracle(out['state'][i,j,0],np.concatenate((a,b)))
            g=standard(m)
            h=g if m==v else standard(v)
            if arm.endswith('o'): h[:272]=g[:272]
            if arm.endswith('h'): h[272:]=g[272:]
            rel.extend(np.linalg.norm(a-b)/np.linalg.norm(b) for a,b in ((gm[i,j],g),(gv[i,j],h)))
    print(kind,'all held m/v gradients vs stock FP64 CPU number median max relative',len(rel),np.median(rel),max(rel))
    assert max(rel)<.001


def local():
    from response import BRANCH,AGES,HORIZONS
    src=load(ROOT/'prefix.npz')
    d=load(ROOT/'local_obs.npz')
    chain=Chain(512,tuple(reversed(BRANCH)))
    for i,j in [(0,0),(5,1),(70,2),(124,3)]:
        z=src['state'][i,j]
        chain.start(np.repeat(z[None],512,0),AGES[j],TRAIN+1000+4*i+j,np.full(512,src['mask'][i]))
        grid=[AGES[j]+k for k in HORIZONS]
        out=chain.frames(grid)
        u=out['w'][:,::-1].astype(float)-z[0]
        expected=d['var'][i,j].transpose(1,0,2)
        target=d['move'][i,j].transpose(1,0,2)
        np.testing.assert_array_equal(out['x'][:,:,0,0],d['draw'][i,j].T)
        np.testing.assert_allclose(u.var(0,ddof=1),expected,rtol=1.e-6,atol=1.e-23)
        np.testing.assert_allclose(u.mean(0),target,rtol=1.e-6,atol=1.e-15)
        print('local reversed, variance and mean via NumPy all arms and horizons',i,j,
              np.max(abs(u.var(0,ddof=1)-expected)),np.max(abs(u.mean(0)-target)))


if __name__=='__main__':
    replay('main',4096)
    replay('select',1024)
    local()
    resources()
