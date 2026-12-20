"""Local sources of discrepancy. No changes to the production streams."""
from functools import cache
from time import monotonic

from base import Paired, HERE, CE, CUDA, BASE, END, arc, flat, grouped, th, train, np, digest, multiplier
from check import stock_init

LOCAL = (0, 1, 63, 16383, 16384, 65536, 524288, END-1)


@cache
def instrument():
    src = (HERE / '.cache' / 'grad.cu').read_text()
    changes = {
        'int measure)': 'int measure, unsigned char *out_mask, const unsigned char *copy, int force)',
        'h[t] = fmaxf(0.f,z);': '''h[t] = fmaxf(0.f,z);
        out_mask[((m*1024+row)*10+t)*16+i] = h[t]>0;''',
        'u = h[t]>0 ? u : 0;': 'u = (force ? copy[((m*1024+row)*10+t)*16+i] : h[t]>0) ? u : 0;',
    }
    for key, value in changes.items():
        assert src.count(key) == 1
        src = src.replace(key, value)
    return th.cuda._compile_kernel(src, 'backward')


def grouped_grad(w, x, y, copy=None):
    """Identical computation plus a mask output and optional backward-only mask input."""
    n = w.numel()//432
    tmp = w.new_empty((n,64,27,16))
    loss = w.new_empty((n,1024))
    active = th.empty((n,1024,10,16), device=CUDA, dtype=th.bool)
    given = active if copy is None else copy.contiguous()
    assert w.is_contiguous() and x.is_contiguous() and y.is_contiguous()
    instrument()(grid=(64,n,1), block=(256,1,1),
                 args=[x,w,y,tmp,loss,1,active,given,int(copy is not None)])
    p = tmp.sum(1)
    grad = th.cat((p[:,0], p[:,1:17].transpose(1,2).flatten(1), p[:,17:].flatten(1)), 1)
    return grad, active, loss.mean(1)


def explicit(w, x, y, mask=None):
    """FP64 autograd. Keep actual activations when replacing the local derivative."""
    w = w.detach().double().requires_grad_(True)
    a, r, o = w[:16], w[16:272].view(16,16), w[272:].view(10,16)
    h = w.new_zeros((len(x),16))
    acts = []
    for j, xt in enumerate(x.double().T):
        z = h @ r.T + xt[:,None] * a
        h = th.relu(z)
        acts.append(h.detach()>0)
        if mask is not None:
            h = h.detach() + mask[:,j]*(z-z.detach())
    loss = CE(h @ o.T, y)
    return th.autograd.grad(loss, w)[0], th.stack(acts,1), loss.detach()


def sensor(net):
    def watch(module, inputs, output):
        net.observed = output[0].detach()
    net.rnn.register_forward_hook(watch)


def stock_grad(net, x, y):
    loss = CE(net(x), y)
    grad = flat(th.autograd.grad(loss, list(net.parameters())))
    return grad, (net.observed > 0).contiguous(), loss.detach()


def sumsq(a):
    return a.double().square().sum()


def rel(x, ref):
    return (sumsq(x.double()-ref)/sumsq(ref)).sqrt()


def locked_chain(seed):
    """A shadow update with G's true forward pass but stock's derivative masks at every step."""
    original = train.backward
    inspect_grad = instrument()
    active = th.empty((1024,10,16),device=CUDA,dtype=th.bool)
    given = th.zeros_like(active)
    def modified(*,grid,block,args):
        inspect_grad(grid=grid,block=block,args=[*args,active,given,1])
    try:
        train.backward = lambda: modified
        g = train.Chain(np.array([seed]))
    finally:
        train.backward = original
    g.active, g.given = active, given
    return g


def prefixes(seeds, panel, length=256, snapshots=None):
    """Track first separation. All steps, including inert mask changes, receive weight one."""
    start = monotonic()
    data = []
    for seed in seeds:
        a = Paired(int(seed))
        s, g = a.s, a.g
        sensor(s.net)
        shadow = locked_chain(seed)
        shadow.start(g.state())
        cross = stock_init(int(seed)).to(CUDA)
        sensor(cross)
        prev = s.state(0)
        first = True
        rows = []
        for t in range(length):
            prior = th.stack(g.tensors(),1)[0]
            wg = prior[0]
            a.step(t, observe=True)
            ms = (s.net.observed>0).contiguous()
            shadow.given.copy_(ms)
            shadow.graph.replay()
            shadow.age += 1
            gr, mg, ce = grouped_grad(wg, g.x, g.target)
            assert th.equal(gr,g.w.grad)
            flips = (ms!=mg[0]).sum()
            delta = gr[0].double()-s.grad
            raw = fixed = sumsq(delta)
            jump = residual = raw.new_zeros(())
            via_s = via_g = raw.new_zeros(())
            if flips.item():
                changed = ms!=mg[0]
                gs = grouped_grad(prev[0],g.x,g.target)[1][0]
                for p,src in zip(cross.parameters(),wg.split((16,256,160))):
                    p.detach().copy_(src.view_as(p))
                sm = stock_grad(cross,g.x[0],g.target[0])[1]
                via_s = (changed & (ms!=gs)).sum()
                via_g = (changed & (mg[0]!=sm)).sum()
                q, check, ce_copy = grouped_grad(wg,g.x,g.target,ms)
                assert th.equal(check,mg) and th.equal(ce_copy,ce)
                fixed = sumsq(q[0].double()-s.grad)
                g64 = explicit(wg,g.x[0],g.target[0],mg[0])[0]
                q64 = explicit(wg,g.x[0],g.target[0],ms)[0]
                jump = sumsq(gr[0].double()-q[0])
                residual = sumsq((gr[0].double()-q[0])-(g64-q64))
            stock = s.state(t+1)
            dist = (stock-th.stack(g.tensors(),1)[0]).abs().amax(1)
            change = raw.new_zeros(3)
            if first and dist[0].item():
                first = False
                assert th.equal(prev[0],wg)
                assert th.equal(stock_adam(prev,s.grad,t),stock)
                a1 = stock_adam(prior,s.grad,t)
                a2 = stock_adam(prior,gr[0],t)
                change = th.stack([sumsq(a1[0]-stock[0]),sumsq(a2[0]-a1[0]),
                                   sumsq(g.w.detach()[0]-a2[0])])
            prev = stock
            free_w = sumsq(stock[0]-g.w.detach()[0])
            lock_w = sumsq(stock[0]-shadow.w.detach()[0])
            if not rows:
                assert th.equal(shadow.x, g.x)
                assert th.equal(shadow.w.grad, grouped_grad(wg,g.x,g.target,ms)[0])
            rows.append(th.stack([flips,raw,fixed,jump,residual,sumsq(s.grad),
                                  (ce[0]-s.loss).abs(),*dist,free_w,lock_w,via_s,via_g,*change]))
            if t+1 in panel[seed]:
                assert np.array_equal(a.states(t+1),panel[seed][t+1]), (seed,t+1)
        a.states(length)
        end = shadow.state()[0]
        if snapshots is not None:
            snapshots.append(end)
        data.append(th.stack(rows).cpu().numpy())
    data = np.stack(data)
    d = data.reshape(-1,data.shape[-1])
    f = d[d[:,0]>0]
    print('prefix n, updates, replay SHA256, elapsed',len(seeds),length,digest(data),
          round(monotonic()-start,2))
    print('backward mask mismatch steps, flips, raw, copied, jump, jump-residual squared sums',
          len(f), f[:,:5].sum(0))
    return data


def stock_adam(state, grad, t, lr_t=None):
    """Real default AdamW at a given age. Same parameter shapes as DistRNN."""
    shapes = [(16,1),(16,16),(10,16)]
    blocks = state.clone().split((16,256,160),dim=1)
    params = [th.nn.Parameter(q[0].view(shape)) for q,shape in zip(blocks,shapes)]
    lr = .01*multiplier(t if lr_t is None else lr_t,BASE)
    opt = th.optim.AdamW(params,lr=lr,weight_decay=.001)
    for p,q,g in zip(params,blocks,grad.split((16,256,160))):
        p.grad = g.view_as(p)
        opt.state[p].update(step=th.tensor(float(t)),exp_avg=q[1].view_as(p),
                            exp_avg_sq=q[2].view_as(p))
    opt.step()
    for p in params:
        assert opt.state[p]['step'].item()==t+1
    return th.stack([flat(params),flat(opt.state[p]['exp_avg'] for p in params),
                     flat(opt.state[p]['exp_avg_sq'] for p in params)])


def exact_adam(state, grad, t):
    w,m,v = state.double()
    g = grad.double()
    m = .9*m + .1*g
    v = .999*v + .001*g.square()
    rate = .01 * multiplier(t,BASE)
    w = (1-.001*rate)*w - rate*m/(1-.9**(t+1))/((v/(1-.999**(t+1))).sqrt()+1e-8)
    return th.stack((w,m,v))


def at_state(seed, t, source, dest, batch, target, grad, mask, loss, proof=None):
    """Adjudicate a single age, including matched gradient, data and clock controls."""
    x = train.stock_x(seed,t)
    y = arc().task_2nd_argmax(x)
    assert th.equal(x,batch) and th.equal(y,target)
    wrong = train.stock_x(seed,t+1)
    net = stock_init(seed).to(CUDA)
    sensor(net)
    for p,src in zip(net.parameters(),source[0].split((16,256,160))):
        p.detach().copy_(src.view_as(p))
    assert th.equal(flat(net.parameters()),source[0])
    g,ms,ce = stock_grad(net,x,y)
    ref,m64,ce64 = explicit(source[0],x,y)
    s64 = explicit(source[0],x,y,ms)[0]
    g64 = explicit(source[0],x,y,mask)[0]
    if proof is not None:
        proof.append((x.cpu().numpy(),y.cpu().numpy(),
                      np.packbits(th.stack([ms,mask]).cpu().numpy(),axis=-1),
                      th.stack([s64,g64]).cpu().numpy()))
    copied = grouped_grad(source[0],batch,target,ms)[0][0]
    stock = stock_adam(source,g,t)
    matched = stock_adam(source,grad,t)
    ideal = exact_adam(source,grad,t)
    # The three false clocks isolate bias correction from learning rate and data.
    shifted = stock_adam(source,grad,t+1,lr_t=t)
    off_lr = stock_adam(source,grad,t,lr_t=t+1)
    # Single-ULP data treatment, keeping y fixed and auditing actual relabels.
    direction = th.where(x>0,th.inf,-th.inf)
    edit = th.nextafter(x,direction)
    g_edit,m_edit,_ = stock_grad(net,edit,y)
    edited = stock_adam(source,g_edit,t)
    delta_v = dest[2].double()-stock[2]
    predicted = .001*(grad.double().square()-g.double().square())
    scale = th.maximum(dest[2].max(),stock[2].max())
    residual = (delta_v-predicted).abs().max()/(np.finfo('f').eps*scale.double())
    worst = delta_v.abs().argmax()
    vals = dict(
        flips=(mask!=ms).sum(), sm64=(ms!=m64).sum(), gm64=(mask!=m64).sum(),
        dw=(dest[0]-stock[0]).abs().max(),dm=(dest[1]-stock[1]).abs().max(),
        dv=delta_v.abs().max(), dce=(ce-loss).abs(), rg=rel(grad,g),rv=rel(dest[2],stock[2]),
        same_w=(dest[0]-matched[0]).abs().max(),same_m=(dest[1]-matched[1]).abs().max(),
        same_v=(dest[2]-matched[2]).abs().max(), eps_residual=residual,
        copied_rg=rel(copied,g), s64_rg=rel(g,s64), g64_rg=rel(grad,g64),
        stock64=rel(g,ref),group64=rel(grad,ref), ce64=(loss.double()-ce64).abs(),
        ideal_w=(dest[0]-ideal[0]).abs().max(),ideal_m=rel(dest[1],ideal[1]),
        ideal_v=rel(dest[2],ideal[2]), scale=scale, index=worst,
        v_at=stock[2,worst],g_at=g[worst],gg_at=grad[worst],
        delta_at=delta_v[worst],pred_at=predicted[worst],
        next_x=(x!=wrong).sum(),next_y=(y!=arc().task_2nd_argmax(wrong)).sum(),
        next_bias=(shifted[0]-matched[0]).abs().max(),next_lr=(off_lr[0]-matched[0]).abs().max(),
        edit_rg=rel(g_edit,g),edit_dv=(edited[2]-stock[2]).abs().max(),
        edit_flips=(m_edit!=ms).sum(),edit_labels=(y!=arc().task_2nd_argmax(edit)).sum())
    return tuple(vals), th.stack(tuple(vals.values())).cpu().numpy(), th.stack(
        [source[0],source[1],source[2],g,grad,*stock,*dest,*matched]).cpu().numpy()


def signed_zero(g,seed):
    w = g.w[0].detach().clone()
    g.advance(1)
    stock = train.stock_x(seed,1359)
    x = g.x[0]
    y = g.target[0]
    where = (x.view(th.int32)!=stock.view(th.int32)).nonzero()
    assert where.tolist()==[[501,9]] and th.equal(x,stock)
    a = grouped_grad(w,x,y)
    b = grouped_grad(w,stock,y)
    assert th.equal(a[0][0],g.w.grad[0])
    net = stock_init(seed).to(CUDA)
    sensor(net)
    for p,src in zip(net.parameters(),w.split((16,256,160))):
        p.detach().copy_(src.view_as(p))
    c,d = stock_grad(net,x,y),stock_grad(net,stock,y)
    ok = [th.equal(i,j) for i,j in [*zip(a,b),*zip(c,d)]]
    print('signed-zero t=1359 (501,9) stock/grouped',stock[501,9].item(),x[501,9].item(),
          'equal gradient mask CE grouped/stock',ok)
    assert all(ok)


def local(panel, ages=LOCAL, first_seed=5552000):
    """Unmodified grouped path with all fresh local seeds and the long-run anchor."""
    start = monotonic()
    seeds = np.arange(first_seed,first_seed+8)
    main = 5551000
    g = grouped([main,*seeds])
    rows,states,checks,proof = [],[],[],[]
    for t in sorted(set(ages) | {1359} | {a for a in panel[main] if a<=max(ages)+1}):
        if t < g.age:
            continue
        g.advance(t-g.age)
        if t in panel[main]:
            checks.append((t,int(np.array_equal(g.state()[0],panel[main][t][1]))))
        if t == 1359:
            signed_zero(g,main)
            continue
        if t not in ages:
            continue
        src = th.stack(g.tensors(),1)
        g.advance(1)
        dst = th.stack(g.tensors(),1)
        gr,mask,loss = grouped_grad(src[:,0].contiguous(),g.x,g.target)
        assert th.equal(gr,g.w.grad)
        if t+1 in panel[main]:
            checks.append((t+1,int(np.array_equal(g.state()[0],panel[main][t+1][1]))))
        batch = []
        for j,seed in enumerate(seeds,1):
            keys,values,raw = at_state(int(seed),t,src[j],dst[j],g.x[j],g.target[j],gr[j],mask[j],loss[j],
                                        proof if j==1 else None)
            rows.append(values)
            states.append(raw)
            batch.append(values)
        print('local age',t,'max flips W m v CE relgrad relv',
              np.max(batch,axis=0)[[0,3,4,5,6,7,8]],'elapsed',round(monotonic()-start,2))
    print('simultaneous n=9 vs n=1 equality at production snapshots',checks)
    inputs,labels,masks,grads = map(np.stack,zip(*proof))
    return dict(inputs=inputs,labels=labels,masks=masks,grads=grads,
                local=np.array(rows).reshape(len(ages),len(seeds),-1),keys=np.array(keys),
                ages=np.array(ages),local_seeds=seeds,local_raw=np.array(states),
                checks=np.array(checks))


def coefficients():
    """Isolate Adam's scalar arithmetic, even when gradients and both moments coincide."""
    t = np.arange(END,dtype=np.float64)
    rate = .01*np.minimum(1,t/BASE)*np.maximum(.01,.01**(2*t/END))
    stock_scale = (rate/(1-.9**(t+1))).astype('f').astype(float)
    stock_bc = np.sqrt(1-.999**(t+1)).astype('f').astype(float)
    stock_decay = (1-.001*rate).astype('f')
    lr = th.as_tensor(rate,device=CUDA,dtype=th.float32)
    clock = th.arange(1,END+1,device=CUDA,dtype=th.float32)
    # torch.optim.adam._multi_tensor_adam, capturable=True. Compare the epsilon-free prefactor.
    bc1 = th._foreach_pow(.9,[clock])[0]
    bc2 = th._foreach_pow(.999,[clock])[0]
    device_scale = (1/((1-bc1)/lr)).cpu().numpy().astype(float)
    device_bc = (1-bc2).sqrt().cpu().numpy().astype(float)
    device_decay = (1-.001*lr).cpu().numpy()
    a,b = stock_scale*stock_bc,device_scale*device_bc
    q = np.divide(b-a,a,out=np.zeros_like(a),where=a!=0)
    print('Adam scalar controls (ignoring epsilon), max abs/relative effective rate difference, ages,',
          'device-vs-stock decay factor mismatches',np.max(abs(a-b)),np.max(abs(q)),
          np.argmax(abs(a-b)),np.argmax(abs(q)),np.count_nonzero(device_decay!=stock_decay))
    print('signed relative at ages 1 63 255 4095 16383 65536 last',
          q[[1,63,255,4095,16383,65536,-1]])
