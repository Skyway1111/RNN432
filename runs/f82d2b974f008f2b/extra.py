"""Additional class and path controls on the same 16x10 conditional forecast."""
from train import *
from grade import raw
from score import assess, combine, weights, panels, scores, SCORED

NAMES = ('N','P','block','trace','ray','pair')


class Controls(Chain):
    def predict(self):
        a,e,o,f = self.split(gradient(self.op,self.x,self.w[:,:1].contiguous(),self.cuts[:,:1].contiguous()))
        g,d,n = self.g,self.d,self.n
        wi,wh,wo,_ = self.split(self.w[:,0])
        wh,wo = wh.view(g,d,d),wo.view(g,n,d)
        _,de,_,df = self.split(self.w[:,1:]-self.w[:,:1])
        # Evaluate each block of the second direction separately on the same Jacobian.
        de = t.cat((de,t.zeros_like(de[:,:1])),1).view(-1,d,d)
        df = t.cat((df,df[:,1:2]),1)
        df[:,1].zero_()
        df = df.view(-1,d,d)
        def rep(x):
            return x.repeat_interleave(6,dim=0)
        r = rep(wh)
        h = [(self.x[:,:,0,None]*wi[:,None]).relu()]
        v = t.zeros(g*6,B,d,device='cuda')
        for i in range(1,n):
            dr = df if i==n-1 else de
            u = t.bmm(h[-1],wh.mT)+self.x[:,:,i,None]*wi[:,None]
            v = (t.bmm(v,r.mT)+t.bmm(rep(h[-1]),dr.mT))*rep(u>0)
            h.append(u.relu())
        p = t.bmm(h[-1],wo.mT).softmax(-1)
        dz = t.bmm(v,rep(wo).mT).view(g,6,B,n)
        fb = p[:,None]*(dz-(p[:,None]*dz).sum(-1,keepdim=True))
        centered = dz-dz.mean(-1,keepdim=True)
        fb[:,2] = centered[:,2]*((1-p.square().sum(-1,keepdim=True))/(n-1))
        ray = dot(centered[:,3],fb[:,3])/dot(centered[:,3],centered[:,3]).clamp_min(1e-30)
        fb[:,3] = ray[...,None]*centered[:,3]
        prob,ids = p.topk(2,-1)
        diff = dz[:,4].gather(-1,ids)
        edge = (diff[...,0]-diff[...,1])*prob[...,0]*prob[...,1]
        fb[:,4].zero_().scatter_(-1,ids,t.stack((edge,-edge),-1))
        u = t.bmm(fb.view(-1,B,n),rep(wo))/B
        be = t.zeros_like(de)
        for i in range(n-1,0,-1):
            u = u*rep(h[i]>0)
            mat = t.bmm(u.mT,rep(h[i-1]))
            if i==n-1:
                bf = mat.view(g,6,-1)
            else:
                be += mat
            u = t.bmm(u,r)
        bf[:,1].copy_(bf[:,5])
        ge = t.cat((e+f,e+be.view(g,6,-1)[:,:5]),1)
        gf = t.cat((e+f,f+bf[:,:5]),1)
        return a.expand(-1,6,-1),ge,o.expand(-1,6,-1),gf


def run():
    tr = Controls(16,PREDS)
    results,archives = [],[]
    for i in range(0,COUNT,GROUP):
        cut = raw(16,i,'cut',1)
        tr.reset(cut['state'],8192,source(16,i,2))
        alt = tr.frames(8192,GRID[:3])
        orig = raw(16,i,'pred',1)
        np.testing.assert_array_equal(alt['x'],orig['x'])
        np.testing.assert_array_equal(alt['w'][:,:,:2],orig['w'][:,:,:2])
        print('Full P independently reproduced for',i,digest(alt['w']))
        save(CACHE/f'alt_{i}.npz',**alt)
    for i in range(0,COUNT,GROUP):
        proposed = data(CACHE/f'alt_{i}.npz')['w']
        live = combine(raw(16,i,'live',1)['w'],16)
        archives.append(proposed[:,1])
        for k in range(GROUP):
            panel = panels(16,i+k,device='cuda')
            seq = []
            for j in range(3):
                w = live[k,j]
                z = scores(weights(w,16,'cuda'),panel[-2],SCORED.index('D'))
                rows = []
                for name in ('J','C'):
                    b = w[SCORED.index(name)]
                    if name=='C':
                        z[SCORED.index('J')].copy_(z[SCORED.index(name)])
                    rows.append(assess(proposed[k,j],z,b,16,panel,'cuda'))
                seq.append(t.stack(rows))
            results.append(t.stack(seq))
    save(HERE/'extra.npz',out=t.stack(results).cpu().numpy(),w=np.concatenate(archives))
    resources()


if __name__=='__main__':
    run()
