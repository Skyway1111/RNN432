"""Independent Torch reconstruction of all ten primary contrasts from checkpoints."""
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)
eye = torch.eye(10,dtype=torch.float64)


def evaluate(w,x):
    z,d = [],[]
    inc = torch.diff(torch.cummax(x[:1024].clamp(min=0),1)[0],dim=1,prepend=torch.zeros((1024,1)))
    for b in torch.split(w,12):
        a = b[:,None,:16]
        r = b[:,16:272].reshape(-1,16,16).transpose(1,2)
        o = b[:,272:].reshape(-1,10,16).transpose(1,2)
        h = torch.zeros((len(b),len(x),16),dtype=torch.float64)
        e = torch.zeros((len(b),16),dtype=torch.float64)
        for t in range(10):
            h = torch.baddbmm(x[None,:,t,None]*a,h,r).relu_()
            e += ((h[:,:1024]/a-inc[None,:,t,None])**2).sum(1)
        e[b[:,:16]<=0] = torch.inf
        d.append(torch.where((a[:,0]>0).any(1),e.argmin(1),-1))
        z.append((h@o).float())
    return torch.cat(z),torch.cat(d)


def mix(z,coef):
    v = eye[z.argmax(-1)]*coef[0]
    for t,c in zip((.25,1.,4.),coef[1:]):
        v += c*torch.softmax(z.double()/t,dim=-1)
    return v


def cov(a,b):
    return ((a-a.mean(0))*(b-b.mean(0))).sum()/(len(a)-1)


def clipped_movement(v,init):
    x = v.clone()
    x[:,16:272].clamp_(min=-3.)
    return x-init


def recompute():
    advice = {k:torch.from_numpy(v).double() for k,v in np.load(ROOT/"advice.npz").items()}
    w = {k:torch.from_numpy(v).double() for k,v in np.load(ROOT/"witness.npz").items()}
    x = torch.from_numpy(np.vstack([np.random.default_rng(i).normal(size=(2048,10)) for i in (5636002,5636003)]))
    results = []
    def loss(p,j):
        return sum(((p-w[k][:,j])**2).sum() for k in "12")/2
    results.append(loss(.5*(w["D"][:,0]+w["F"][:,0]),0)/loss(.5*(w["A"][:,0]+w["B"][:,0]),0))
    early,early_role = {},{}
    for k in ("1","2","A","B","D","F","Dp","Fp"):
        t = w[k] if len(k)==2 else w[k][:,2 if k in "AB" else 1]
        z,d = evaluate(t,x)
        early[k],early_role[k] = z.argmax(-1),d
    def match(keys):
        return sum((early[k]==early[r]).double().mean() for k in keys for r in "12")/4
    results.extend([match("DF")-match("AB"),match("DF")-match(("Dp","Fp"))])
    late,role = {},{}
    for k in "12ABCU":
        late[k],role[k] = evaluate(w[k] if k=="C" else w[k][:,-1],x)
    future = [late[k].argmax(-1) for k in "12"]
    y = eye[future[0]]+eye[future[1]]
    b0 = advice["mix"][-1]
    mean = mix(evaluate(advice["target"][:,-1],x)[0],b0[4:]).mean(0)+b0[0]/10
    for i,c in zip((-2,-1,-3),b0[1:4]):
        mean += c*eye[x.argsort(1)[:,i]]
    score = {}
    for name,keys in (("E","AB"),("U","U"),("C","C")):
        coef = advice["mix"+name][-1]
        p = mean.clone()
        for k in keys:
            ref = evaluate(advice["grid"+k][:,-1],x)[0]
            p = p+(mix(late[k],coef)-mix(ref,coef).mean(0))/len(keys)
        descending = torch.sort(p,descending=True)[0]
        excess = (descending.cumsum(-1)-1)/torch.arange(1,11)
        p = torch.relu(p-excess.max(-1,keepdim=True)[0]).float().double()
        score[name] = (cov(p,y)-cov(p,p))/len(x)
    results.extend([score["E"],score["E"]-score["U"],score["E"]-score["C"]])
    same = early_role["A"]==early_role["B"]
    hit = (role["1"]==role["2"]).double()
    results.append(hit[same].mean()-hit[~same].mean())
    results.append(cov((early["A"]==early["B"]).double(),(future[0]==future[1]).double())/len(x))
    forecast = {}
    for name,v in (("E",(w["A"]+w["B"])/2),("U",w["U"])):
        init = w["init"]
        features = torch.cat([torch.ones_like(init[:,None]),init[:,None],v-init[:,None]],1)
        beta = advice["weight"+name][-1,:,0].repeat_interleave(torch.tensor([16,256,160]),dim=0)
        forecast[name] = init+(features.transpose(1,2)*beta).sum(-1)
    results.append(loss(forecast["E"],-1)/loss(forecast["U"],-1))
    a,b,p = (clipped_movement(z,init) for z in (w["1"][:,-1],w["2"][:,-1],forecast["E"]))
    results.append(cov(p,a+b)-cov(p,p)-.25*cov(a,b))
    return np.array([float(z) for z in results])


if __name__=="__main__":
    from primary import primary
    metrics = dict(np.load(ROOT/"metrics.npz"))
    reference = np.array([v[0] for _,v,_,_ in primary(metrics,np.ones((1,96)))])
    estimate = recompute()
    print("Torch reconstructed",estimate)
    print("absolute discrepancy",abs(estimate-reference))
    np.testing.assert_allclose(estimate,reference,atol=1.e-8,rtol=0)
    print("Independent recalculation passed all ten contrasts.")
