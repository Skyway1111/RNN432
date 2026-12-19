"""Cross the weights and data used in the last 128 updates of an exact primary rerun."""
import sys
from train import *
from grade import raw


def one(tr,i):
    ref = raw(16,i,'live',1)
    seed = source(16,i,2)
    tr.reset(raw(16,i,'cut',1)['state'],8192,seed)
    early = tr.frames(8192,GRID[:5])
    for name in ('w','x','align','stats'):
        np.testing.assert_array_equal(early[name],ref[name][:,:5])
    tr.advance(4096-2048-128)
    r = slice(16,272)
    m0 = tr.m[:,0,r].double().clone()
    mom = t.zeros_like(m0)
    weight = t.empty(128,GROUP,2,688,device='cuda')
    inputs = t.empty(128,GROUP,B,10,device='cuda')
    for k in range(128):
        weight[k].copy_(tr.w[:,0:3:2])
        tr.graph.replay()
        inputs[k].copy_(tr.x)
        mom += tr.m[:,0,r]
    m1 = tr.m[:,0,r].double()
    np.testing.assert_array_equal(tr.w.cpu().numpy(),ref['w'][:,5])
    np.testing.assert_array_equal(tr.stats.cpu().numpy(),ref['stats'][:,5])
    np.testing.assert_array_equal(tr.x[:,[0,511,1023]].cpu().numpy(),ref['x'][:,5])
    np.testing.assert_array_equal(pressure(tr.history).cpu().numpy(),ref['align'][:,5])
    print('Exact 13-arm rerun incl Adam dose, pressure, probes and endpoints at +4096',i)
    fixed = tr.w[:,0:3:2]
    mean = weight.double().mean(0).float()
    # [stream, start, path, arm, E/F, coordinate], stream = original, fresh, reversed.
    sums = t.zeros(3,GROUP,3,2,2,256,dtype=t.double,device='cuda')
    cuts = t.full((3*GROUP,6),9,dtype=t.int32,device='cuda')
    t.cuda.manual_seed(BASE+7001+i//GROUP)
    for k in range(128):
        fresh = t.randn(GROUP,B,10,device='cuda')
        x = t.cat((inputs[k],fresh,inputs[127-k]))
        ws = t.cat((weight[k],fixed,mean),1).repeat(3,1,1)
        _,e,_,f = tr.split(gradient(tr.op,x,ws,cuts))
        sums.add_(t.stack((e,f),2).reshape_as(sums))
    e,f = sums.unbind(-2)
    share = dot(e+f,e+f)/(dot(e,e)+dot(f,f)).clamp_min(1e-30)
    xy = cos(e,f)
    np.testing.assert_allclose(xy[0,:,0].cpu().numpy(),ref['align'][:,5,:,0],atol=1e-12)
    frozen = data(HERE/'fixed16x10.npz')['fixed'][i:i+GROUP,1,6,:,0]
    np.testing.assert_allclose(xy[1,:,1].cpu().numpy(),frozen,atol=1e-12)
    t.testing.assert_close(xy[0,:,1:],xy[2,:,1:],rtol=1e-12,atol=1e-12)
    grad = (e+f)[0,:,0,0]
    resid = (grad-(mom+9*(m1-m0))).norm(dim=-1)/grad.norm(dim=-1)
    assert resid.max().item()<1e-4
    # Keep the cancellation and cosine at every dyadic block length on the actual path.
    lengths = []
    for size in (1,2,4,8,16,32,64,128):
        v,u = tr.history.double().reshape(-1,size,GROUP,2,2,256).sum(1).unbind(-2)
        lengths.append(t.stack((cos(v,u),dot(v+u,v+u)/(dot(v,v)+dot(u,u)).clamp_min(1e-30)),-1).mean(0))
    return dict(cos=xy.transpose(0,1).cpu().numpy(),share=share.transpose(0,1).cpu().numpy(),
                residual=resid.cpu().numpy(),duration=t.stack(lengths,1).cpu().numpy())


if __name__=='__main__':
    tr = Chain(16,ARMS)
    count = int(sys.argv[1])
    groups = [one(tr,i) for i in range(0,count,GROUP)]
    if count==COUNT:
        save(HERE/'window.npz',**{k:np.concatenate([g[k] for g in groups]) for k in groups[0]})
    resources()
