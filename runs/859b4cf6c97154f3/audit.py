"""Independent Torch recurrence, finite mask arithmetic and exact trajectory replay."""
from time import process_time
import sys
import numpy as np
import torch

from cohort import read_frozen, data
from design import acquire, forecasts
from score import GROUPS, IDX
from model import NAMES

if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
TARGETS=("positive","any","Q","abs","accuracy","H","C","L","lastH","meanR")


@torch.inference_mode()
def one(w,x,j):
    # Batch all interventions at one tap. Keep time outermost.
    p=torch.tensor(w,dtype=torch.float64)
    a=p[:,:16]
    r=p[:,16:272].view(-1,16,16)
    o=p[:,272:].view(-1,10,16)
    h=torch.zeros((len(w),len(x),16),dtype=torch.float64)
    q=torch.zeros(len(x),dtype=torch.float64)
    inc=torch.zeros_like(a)
    err=torch.zeros_like(a)
    gap=[]
    for v in x.T:
        before=torch.bmm(h,r.transpose(1,2))
        T=-before/a[:,None]
        h=torch.relu(before+v[:,None]*a[:,None])
        gap.append(.5*(torch.erf(T[:,:,j]/np.sqrt(2))-torch.erf(q/np.sqrt(2))))
        target=torch.relu(v-q)
        inc+=((h/a[:,None]-target[:,None])**2).sum(1)
        err+=((T-q[:,None])**2).sum(1)
        q=torch.maximum(q,v)
    winner=torch.where(a>0,inc,torch.inf).argmin(1)
    signed=torch.stack(gap)
    pred=torch.bmm(h,o.transpose(1,2)).argmax(-1)
    gold=x.sort(stable=True,dim=1).indices[:,-2]
    label=pred==gold
    count=(x>x[:,9,None]).sum(1)
    result=[winner,err.argmin(1),signed.mean((0,2)),signed.abs().mean((0,2)),label.double().mean(1),
            *[label[:,mask].double().mean(1) for mask in (count==0,count==1,count>=2)],
            (pred[:,count==0]==9).double().mean(1),r[:,j].mean(1)]
    return torch.stack(result,1).numpy()


def recount(group,mini=False):
    start=process_time()
    cuts=read_frozen()
    raw=data(group)
    ref=data("score-"+group)
    n=min(2,len(raw["ids"])) if mini else len(raw["ids"])
    chosen=[index for index,m in enumerate(GROUPS[group]) if NAMES[m] in
            "N U D VU VD BU BD AU AD FU FD YD GD HD RD IU ID".split()]
    worst=0.
    for i,k in enumerate(raw["ids"][:n]):
        j=int(cuts["which8192"][k,int(group=="neg")])
        x=torch.from_numpy(np.random.default_rng((2373000,int(k),8192)).normal(size=(2048,10)))
        for tap in [2,4]:
            result=one(raw["w"][i,chosen,tap],x,j)
            expected=ref["obs"][i,chosen,tap][:,[IDX[q] for q in TARGETS]]
            np.testing.assert_array_equal(result[:,:2],expected[:,:2])
            np.testing.assert_allclose(result[:,2:],expected[:,2:],atol=1e-10,rtol=1e-10)
            worst=max(worst,np.max(abs(result-expected)))
    print("Torch independent",group,n*len(chosen)*2,"W",TARGETS,"max difference",worst,
          "cpu",round(process_time()-start,2))


def replay(group,index):
    cuts=read_frozen()
    raw=data(group)
    i=int(raw["ids"][index])
    f=forecasts(i)
    for name,x in f.items():
        row=index if name.endswith("E") and group=="neg" else i
        if name.endswith("E") and group!="neg":
            row=int(np.where(cuts["neg"]==i)[0][0])
        np.testing.assert_array_equal(x,cuts[name][row])
    j=int(f["which8192"][int(group=="neg")])
    out=acquire(f["s"][1],j,i,group)
    for key,arr in out.items():
        np.testing.assert_array_equal(arr,raw[key][index])
    print("Exact replay all",group,len(GROUPS[group]),"arms and forecasts at",2362000+i)


if __name__=="__main__":
    args=sys.argv[1:]
    for group in ("main","neg"):
        if "replay" in args:
            replay(group,0)
        if "score" in args or "mini" in args:
            recount(group,"mini" in args)
