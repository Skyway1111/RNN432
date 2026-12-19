"""Independent labels, Torch gradients and optimizer, Walsh/cube identities, matched dose."""
import sys
import time

import numpy as np
import torch

from az import field,zoo
from cube import Cube, panel, split
from engine import CACHE, SIGNS, WIDTHS, start, angular, iid, pack, derivative, evolve

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def labels(x, t):
    i,j,k = np.argsort(-abs(x),axis=-1,kind='stable').T
    s = np.sign(x).prod(1)
    if t=='Q':
        s = -s
    if t=='N':
        s *= np.sign(x[np.arange(len(x)),k])
    y = np.where(s>0,j,k)
    if t=='N':
        np.testing.assert_array_equal(y,x.argsort(axis=1)[:,1])
    return y,j+k-y


def check():
    worst = np.zeros(7)
    for d in WIDTHS:
        w = start(1651000,d)[0]
        a,r,o = split(w)
        for t in 'PQN':
            u = panel(1650110,128)
            cube = Cube(u,t)
            z,last,h,q = cube.forward(w)
            m,tr,demand,l = cube.geometry(z)
            met,ans,ok = cube.measure(z)
            x = (SIGNS[:,None]*u).reshape(-1,3)
            y,b = labels(x,t)
            batch = pack(x[None],t)[0]
            np.testing.assert_array_equal(batch[3:],np.array([y,b]))
            np.testing.assert_array_equal(cube.win.ravel(),y)
            np.testing.assert_array_equal(ok,(tr>demand))
            assert (demand>=-1.e-12).all()
            xp = batch[:3].T.astype(float)
            ww = field.unpack(w.astype(float),d,3)
            hh,prob = field.states(ww,xp)
            adj = np.eye(3)[y]-prob
            g,v = field.minibatch(ww,xp,hh,adj)
            ref=torch.tensor(w,dtype=torch.float64,requires_grad=True)
            net=zoo.initialize(1651000,(d,3)).double()
            xt=torch.tensor(xp,dtype=torch.float64)
            _,ht=net[0](xt[:,:,None])
            logits=net[1](ht[0])
            loss=torch.nn.functional.cross_entropy(logits,torch.tensor(y))
            pt=torch.autograd.grad(-loss,tuple(net.parameters()))
            gt=torch.nn.utils.parameters_to_vector(pt).numpy()
            np.testing.assert_allclose(g,gt,atol=1e-13)
            rn = np.arange(len(x))
            tz = logits.detach().numpy()
            at = tz[rn,y]
            strict = (at>tz[rn,b])&(at>tz[rn,3-y-b])
            np.testing.assert_array_equal(ok,strict.reshape(8,-1).all(0))
            g0,v0,h0 = derivative(w,batch)
            vals,grad,gate = cube.lin(w)
            hidden,wh,wo = ref[:d],ref[d:d*(d+1)].reshape(d,d),ref[-3*d:].reshape(3,d)
            lt=torch.relu(torch.tensor(hh[2])@wh.T+xt[:,2,None]*hidden)@wo.T
            el=(lt[rn,y]-lt[rn,b]).mean()
            hg,=torch.autograd.grad(el,wh)
            pulse=a*u[:,2,None]
            exc = pulse*(1+np.clip(q/np.abs(pulse),-1,1))
            if t!='N':
                f = ((o[cube.B]-o[cube.C])*np.sign(a))[None]
                lead = f*cube.s[1::2,:,None]*(np.abs(q)<np.abs(pulse))/2
                gcheck = lead.reshape(-1,d).T@h.reshape(-1,d)/(len(u)*4)
                np.testing.assert_allclose(gcheck,grad,atol=1e-14)
            err=np.array([np.max(abs(g-g0)),np.max(abs(v-v0)),
                          np.max(abs(hg.numpy().ravel()-h0[d:d*(d+1)])),
                          np.max(abs(grad-hg.numpy())),abs(vals.sum()-tr.mean()),
                          np.max(abs(exc-last[1::2]+last[::2])),np.max(abs(tz-z.reshape(-1,3)))])
            worst=np.maximum(worst,err)
            assert err.max()<5e-6,(d,t,err)
    print('Independent labels, gradient, expected square, late vs Torch, cube derivative, T, clipped pulse, logits, max errors:',worst)
    print('All strict labels and geometry checked on',len(WIDTHS)*3*128,'cubes.')


def replay(steps=128):
    for d in (8,12,16):
        i=1651000
        x=iid(2651000,steps,'P')
        a=start(i,d)
        w,log=evolve(a,0,x,[steps])
        state=zoo.training(zoo.initialize(i,(d,3)))
        for group in state[1].param_groups:
            group['lr']=.01
            group['initial_lr']=.01
        state[2].base_lrs=[.01]
        state[1].param_groups[0]['lr']=0.
        for row in x:
            src=torch.tensor(row[:3].T)
            y,_=labels(src.numpy(),'P')
            zoo.update(state,src,torch.tensor(y))
        truth=zoo.snapshot(state)
        truth[1]*=-1
        diff = np.max(abs(w[0]-truth),1)
        print('Torch P replay',d,steps,'max abs W,m,v',diff,'relative W',np.linalg.norm(w[0,0]-truth[0])/np.linalg.norm(truth[0]))
        if steps<=128:
            assert diff.max()<5e-5
        wt,_=evolve(a,0,x,[steps//2,steps])
        np.testing.assert_array_equal(wt[-1],w[0])


def speed(d=12):
    t=time.process_time()
    seed=1651000
    initial=start(seed,d)
    x=iid(2651000,4096,'P')
    d1=time.process_time()
    a,log=evolve(initial,0,x,[2048,4096])
    d2=time.process_time()
    pulse=angular(1650200,128,4)
    fld=angular(1650201,512,4)
    d3=time.process_time()
    pred,_=evolve(a[0],2048,fld,[4096],block=4)
    d4=time.process_time()
    for sign in [-1,1]:
        value,info=evolve(a[0],2048,x[2048:],[4096],pulse=pulse,rows=np.arange(d//4),dose=sign*.25*log[2048:,0])
        check = (.25*log[2048:,0])**2
        np.testing.assert_allclose(info[:,5],check,atol=1e-14,rtol=1e-6)
        np.testing.assert_allclose(info[:,6],check,atol=1e-14,rtol=1e-5)
        print('target',d,sign,'max relative edit norm / squared movement',
              *(abs(info[:,5:7]/check[:,None]-1).max(0)), 'fallback',info[:,4].sum())
    d5=time.process_time()
    print('CPU d',d,'setup, train4096, panels, field2048, 2 arms2048',np.diff([t,d1,d2,d3,d4,d5]),flush=True)


def challenge():
    from engine import groups, LIB
    worst=np.zeros(4)
    for d in (8,12,16):
        for teacher in ('P','Q','N'):
            w=start(1651001,d)
            same=groups(1650202,4,4,teacher,False)
            fake=groups(1650202,4,4,teacher,True)
            def canon(z):
                ans=z[0].T.reshape(8,-1,5)
                return np.stack([s[np.lexsort(s.T)] for s in ans])
            np.testing.assert_array_equal(canon(same),canon(fake))
            np.testing.assert_array_equal(same[:,3:],fake[:,3:])
            assert (same[:,:3]!=fake[:,:3]).mean()>.8
            out=[]
            for inputs in (same,fake):
                x=inputs[0]
                t,m=np.zeros((2,w.shape[1]),dtype=np.float32)
                LIB.bottleneck(d,x.shape[1],w[0],x,t,m)
                s=slice(d,d*(d+1))
                out.append(t[s])
                x0=torch.tensor(x[:3].T,dtype=torch.float64)
                yi,ci=labels(x0.numpy(),teacher)
                np.testing.assert_array_equal([yi,ci],x[3:])
                wi,r,o=map(lambda v:torch.tensor(v,dtype=torch.float64),split(w[0]))
                r.requires_grad_(True)
                h=torch.zeros((len(x0),d),dtype=torch.float64)
                for col in x0.T:
                    h=torch.relu(h@r.T+col[:,None]*wi)
                z=h@o.T
                k=np.arange(len(x0))
                g=z[k,yi]-z[k,ci]
                l=2*(z[k,yi]-z[k,3-yi-ci])
                bottleneck=torch.where(g<=l,g,l).reshape(8,-1).min(0).values
                tr,=torch.autograd.grad(g.mean(),r,retain_graph=True)
                mr,=torch.autograd.grad((torch.atan(bottleneck/.2)/.2).mean(),r)
                err=np.array([abs(t[s]-tr.numpy().ravel()).max(),abs(m[s]-mr.numpy().ravel()).max()])
                worst[:2]=np.maximum(worst[:2],err)
                assert err.max()<2e-5,(d,teacher,err)
            np.testing.assert_allclose(*out,rtol=1e-5,atol=1e-7)
            data=iid(2651001,4,teacher)
            _,log=evolve(w,0,data,[4])
            for mul in (-1,1):
                _,v=evolve(w,0,data,[4],rows=[0,1],dose=log[:,0]*mul*.5,pulse=same,target=True)
                worst[2:]=np.maximum(worst[2:],abs(v[:,8:10]).max(0))
                assert abs(v[:,8:10]).max()<2e-6
    print('Same sign-wise rows and labels in true and broken cubes, all d=8,12,16 P/Q/N.')
    print('Worst full recurrent T, smoothed margin derivative errors vs Torch, absolute CE and T edit cosines',worst)


if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='speed':
        for d in (4,6,8,10,12,16):
            speed(d)
    else:
        check()
        replay()
        challenge()
