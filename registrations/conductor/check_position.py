from pathlib import Path
from itertools import product
import numpy as np
import torch
from az import zoo
torch.set_num_threads(1)
root=Path(__file__).parent/'rhythm'
@torch.no_grad()
def evaluate(x,p,b,net):
    torch.nn.utils.vector_to_parameters(torch.as_tensor(p).double(),net.parameters())
    h=net[0](x[...,None])[1][0]
    hx=(x-x.mean(0)).T@h/len(x)
    sd=torch.std(h,dim=0,unbiased=False)
    sig=hx/torch.where(sd>0,sd,1)
    angle=torch.arange(10,dtype=torch.float64)[None]*torch.arange(1,6)[:,None]*(np.pi/5)
    p=((angle.sin()@sig)**2+(angle.cos()@sig)**2).sum(1)
    p[4]*=.5
    pred=net[1](h).argmax(1)
    idx=x.topk(2).indices[:,1]
    win=(b[:,pred]==b[:,idx]).mean(1)
    return (p/p.sum()).numpy(),win,float((idx==pred).double().mean())
def run(group):
    model=zoo.initialize(0).double()
    x=torch.randn(8192,10,dtype=torch.float64,generator=torch.Generator().manual_seed(866880))
    results=[]
    for s in group:
        source=np.load(root/f'weights_{s}.npz')
        b,a,r=source['b'][:5],source['a'][2:7,4],source['r'][2:7]
        rows=[]
        for k in range(5):
            v=a[k]
            phase,w,acc=evaluate(x,v,b,model)
            row=[float(phase.argmax()==k),phase[k],w[k],acc]
            for i in (-2,2):
                mix=v.copy()
                mix[:16]=a[(k+i)%5,:16]
                mix[272:]=0
                val=evaluate(x,mix,b,model)[0]
                row.extend([float(val.argmax()==k),val[k]-val[(k+i)%5]])
            for t in (2,3,5):
                z,g,score=evaluate(x,r[k,t],b,model)
                row.extend([z[k],float(z.argmax()==k),g[k]-(g.sum()-g[k])/4,score])
            rows.append(row)
        results.append(np.mean(rows,0))
    print('mean training peak, power, group acc, task acc, two crosses peak, advantage, then +64/256/1024 power, peak, grouping advantage, task acc')
    print(np.stack(results).mean(0))
if __name__=='__main__':
    import sys
    run([5] if 'test' in sys.argv else range(866000,866048))
