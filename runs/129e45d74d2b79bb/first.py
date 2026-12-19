"""Independent replay of the first real batch and the moment split from saved inputs."""
import sys

import numpy as np
import torch as th

from az.zoo import initialize
from forecast import ARMS,design,fields,predict
from pack import COUNT,gather,load
from spec import CACHE,FIRST,HERE,INDEX,PILOT,TEST,digest
from train import first_step_check,forward,reference,vector

th.set_num_threads(1)


def draws(first,n):
    out = []
    for seed in range(first,first+n):
        th.cuda.manual_seed(seed+2000000)
        x = th.randn(1024,10,device='cuda').cpu().numpy()
        with np.load(CACHE/f'train{seed}.npz') as f:
            np.testing.assert_array_equal(x[::511],f['x'][0])
        out.append(x)
    return np.stack(out)


def gradients(net,x,src):
    q = th.tensor(reference(x.astype(float)))
    x = th.tensor(x).double()
    y = x.argsort(1)[:,-2]
    out = []
    for j,teacher in [(0,y),(0,y),(8,y),(5,y),(0,q)]:
        with th.no_grad():
            a = th.tensor(src[j],dtype=th.float64)
            for p,u in zip(net.parameters(),a.split((16,256,160)),strict=True):
                p.copy_(u.view_as(p))
        z = forward(net,x)
        loss = th.nn.functional.cross_entropy(z,teacher)
        out.append(vector(th.autograd.grad(loss,tuple(net.parameters()))).numpy())
    return np.stack(out)


def check():
    net = initialize(PILOT).double()
    a = vector(net.parameters()).numpy()
    x = np.random.default_rng(PILOT).normal(size=(1024,10))
    src = np.tile(a,(9,1))
    g = gradients(net,x,src)
    np.testing.assert_array_equal(g[:4],np.broadcast_to(g[0],g[:4].shape))
    assert np.linalg.norm(g[0]-g[4])>0
    print('CPU gradient reconstruction smoke passed')


def audit(data,x):
    net = initialize(PILOT).double()
    q = design(TEST+10,16384)
    samples = np.random.default_rng(TEST+11).normal(size=(65536,10))
    gradient_gap,one,shadow,alignment = [],[],[],[]
    for i,src in enumerate(data['src']):
        np.testing.assert_array_equal(x[i,::511],data['x'][i,0])
        cpu = initialize(int(data['seeds'][i]))
        np.testing.assert_array_equal(vector(cpu.parameters()).numpy(),src[8])
        switch = src[:5].astype(float)
        estimate = fields(switch[0],q,samples)
        dx,pred = predict(switch,estimate)
        for k,v in (('forces',estimate),('dx',dx),('pred',pred)):
            np.testing.assert_allclose(data[k][i],v,atol=1e-12,rtol=1e-12)
        direct = gradients(net,x[i],src)
        recorded = data['g'][i].astype(float)
        gradient_gap.append(abs(direct-recorded).max(1))
        batch = {'w':data['w'][i],'log':data['log'][i]}
        one.append(first_step_check(src,{**batch,'g':recorded},65536))
        g = direct[0]
        delta,_ = predict(src.astype(float),[data['forces'][i,0],g,g*g])
        # Empirical direction with independent gradients and no substitution of the observed displacement.
        for j,arm in enumerate(ARMS):
            actual = data['w'][i,INDEX[arm+'C',1]].astype(float)-src[0]
            analytic = delta[j,0]
            shadow.append(np.max(abs(actual-analytic)))
            alignment.append((actual@analytic)/max(1e-30,np.linalg.norm(actual)*np.linalg.norm(analytic)))
            if shadow[-1]>1e-4:
                k = np.argmax(abs(actual-analytic))
                print('CPU substitution',data['seeds'][i],arm+'C','coordinate',k,
                      'CPU/CUDA gradient',g[k],recorded[0,k],'predicted/actual step',analytic[k],actual[k])
    print('Input SHA256',digest((x,)),x.shape)
    print('Initial weights and all four forecast horizons regenerated from switch state',len(x))
    print('Direct CPU double vs CUDA FP32 max absolute gradient diff, AC FE IE NC KC',np.max(gradient_gap,0))
    print('Recorded g worst one-step weight error vs FP64 AdamW incl resets',max(one))
    print('Independent CPU gradients, max absolute weight residual and min cosine 9 C arms',max(shadow),min(alignment))
    assert max(one)<1e-4
    print('CPU gradient substitution residual >1e-4',sum(v>1e-4 for v in shadow),'of',len(shadow))
    for arm,errors in zip(ARMS,np.reshape(shadow,(len(x),-1)).T,strict=True):
        print('Max gradient-substitution weight residual',arm+'C',errors.max())


if __name__=='__main__':
    op = sys.argv[1]
    if op=='check':
        check()
    elif op=='inputs':
        x = draws(FIRST,COUNT)
        print('Reconstructed first post-switch minibatches. Checked keyed inputs; SHA256',digest((x,)))
        np.save(HERE/'inputs.npy',x)
    elif op=='audit':
        audit(load(),np.load(HERE/'inputs.npy'))
