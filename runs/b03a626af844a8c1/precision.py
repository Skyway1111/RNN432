"""Exploratory common-weight arithmetic controls. No retraining."""
import sys
from base import CUDA, HERE, CE, multiplier, BASE, setup, memory, np, th, train
from check import stock_init
from mechanics import explicit, rel, sensor, stock_grad, stock_adam
from rounding import contractions
from panel import save
from inversion import invert_local


def decay():
    # A zero-gradient test isolates a one-ULP difference in decoupled shrinkage.
    t = 118018
    rate = .01*multiplier(t,BASE)
    results = []
    for capturable in (False,True):
        p = th.nn.Parameter(th.ones(1,device=CUDA))
        lr = th.tensor(rate,device=CUDA) if capturable else rate
        opt = th.optim.AdamW([p],lr=lr,weight_decay=.001,capturable=capturable,foreach=True)
        opt.state[p].update(step=th.tensor(float(t),device=CUDA if capturable else 'cpu'),
                            exp_avg=th.zeros_like(p),exp_avg_sq=th.zeros_like(p))
        p.grad = th.zeros_like(p)
        opt.step()
        results.append(p.item())
    print('zero-gradient age',t,'stock/device shrinkage',results,'ulp gap',
          np.diff(np.array(results,dtype='f').view('i'))[0])


def factors(net,y,gs):
    h = net.observed
    last = h[:,-1].detach().requires_grad_(True)
    delta = th.autograd.grad(CE(net.linear(last),y),last)[0]
    r = net.rnn.weight_hh_l0.detach()
    dz = []
    for j in reversed(range(1,10)):
        dz.append(delta*(h[:,j]>0))
        delta = dz[-1]@r
    d = th.stack(dz[::-1],1).flatten(0,1).double().cpu().numpy()
    a = h[:,:-1].flatten(0,1).double().cpu().numpy()
    ref = gs[16:272].reshape(16,16).cpu().numpy()
    return np.linalg.norm(contractions(d,a)-ref,axis=(1,2))


def control(z, name='precision.npz'):
    raw = z['local_raw'].reshape(len(z['ages']),len(z['local_seeds']),14,432)
    rows,errors,v_err = [],[],[]
    inv = invert_local(z)
    for k,t in enumerate(z['ages']):
        for j,seed in enumerate(z['local_seeds']):
            x = train.stock_x(seed,t)
            y = x.argsort(-1)[:,-2]
            w,_,_,gs,gg = th.as_tensor(raw[k,j,:5],device=CUDA)
            net = stock_init(seed).to(CUDA)
            sensor(net)
            for p,src in zip(net.parameters(),w.split((16,256,160))):
                p.detach().copy_(src.view_as(p))
            ref,mask,_ = explicit(w,x,y)
            entries,vs = [],[]
            src = th.as_tensor(raw[k,j,:3],device=CUDA)
            grouped = th.as_tensor(raw[k,j,10],device=CUDA)
            for enabled,tf32 in [(True,True),(True,False),(False,False)]:
                with th.backends.cudnn.flags(enabled=enabled,benchmark=False,deterministic=True,
                                             allow_tf32=tf32):
                    g,m,_ = stock_grad(net,x,y)
                if tf32:
                    assert th.equal(g,gs)
                    errors.append(factors(net,y,gs))
                vs.append((stock_adam(src,g,int(t))[2]-grouped).abs().max())
                entries.extend([rel(g,ref),rel(g,gs),rel(g,gg),(m!=mask).sum()])
            entries.append(rel(gg,ref))
            rounded = th.as_tensor(inv[k,j,0],device=CUDA)
            entries.extend([rel(rounded,gs),rel(rounded,ref)])
            rows.append(th.stack(entries).cpu().numpy())
            v_err.append(th.stack(vs).cpu().numpy())
    data = np.stack(rows).reshape(len(z['ages']),len(z['local_seeds']),-1)
    err = np.stack(errors).reshape(len(z['ages']),-1,4)
    v_err = np.stack(v_err)
    print('max |Δv| vs grouped, count >=2e-6, stock/no TF32/no cuDNN',
          v_err.max(0),np.sum(v_err>=2e-6,axis=0))
    print('per age med recurrent gradient residual vs stock using observed hidden outputs,',
          'normalized by unrounded, order none/delta/h/both rounded')
    print(np.median(err/err[:,:,:1],axis=1))
    print('pooled squared residual ratios',np.sum(err**2,axis=(0,1))/np.sum(err[:,:,0]**2))
    d10 = np.abs(inv[:,:,1]-raw[:,:,7]).max(-1)
    print('G10 vs stock maximum v and count >=2e-6',d10.max(),np.count_nonzero(d10>=2e-6))
    print('G10 vs S rel g median by age',np.median(data[:,:,13],axis=1))
    save(HERE/'.cache'/name,modes=data,round_errors=err,v_err=v_err,inverted=inv)
    print('per age median rel grad vs FP64 native: stock, no TF32, no cuDNN, grouped')
    for t,a in zip(z['ages'],data):
        print(int(t),np.median(a[:,[0,4,8,12]],axis=0))
    print('changed vs stock gradients no TF32/no cuDNN',np.count_nonzero(data[:,:,[5,9]],axis=(0,1)),
          'mask disagreements vs FP64 native stock/no TF32/no cuDNN',data[:,:,[3,7,11]].sum((0,1)))
    print('max rel grad vs grouped stock/no TF32/no cuDNN',data[:,:,[2,6,10]].max((0,1)))


if __name__=='__main__':
    setup()
    decay()
    if 'repeat' in sys.argv:
        from study import read, repeat_local
        from mechanics import local
        sg,_ = read([5551000])
        data = local(sg,first_seed=5557000)
        save(HERE/'.cache'/'rep_local.npz',**data)
        repeat_local(data)
        control(data,'rep_precision.npz')
    else:
        with np.load(HERE/'.cache'/'local.npz') as z:
            control(z)
    memory()
