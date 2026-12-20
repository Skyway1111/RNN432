"""Separate development panel comparing sign partitions and per-band contributions."""
from pilot import *

def design_dev():
    for b in range(6):
        for j in range(3):
            z=rng(5450100+b,j).standard_normal(432)
            c=contexts(rng(5450200+b,j),384)
            for s,scale in enumerate(SCALES):
                yield b,j,s,read_model(b)+scale*z,c

def compare():
    m={'s4':(), 'near':(4,1,'near'),'x':(4,2,'near'),'sign':(4,1,'near',None,6),'pair':(4,2,'near',None,6),
       'first':(4,2,'near',None,4),'latest':(4,2,'near',None,7),'cheap':(2,3,'near',None,6),'all':(4,2,'near',None,3)}
    vals=[]
    start=time.perf_counter()
    for b,j,s,w,c in design_dev():
        forecasts=[]
        for name,args in m.items():
            p,cost=estimate(w,c,*args) if args else reuse(w,c)
            forecasts.append([p,cost])
        truth=[]
        for t in range(2):
            g=rng(5450300+b,j,s,t)
            truth.append(np.concatenate([sample(w,u,32,g,gates=False)[0] for u in np.array_split(c,6)]))
        actual=np.array(truth)
        v=[]
        for p,cost in forecasts:
            e=(p-actual).mean(2)*masses(c)[None,:,0]*7
            d=e.sum(-1)
            v.append(np.r_[cost[:,:3].sum(1).mean(),d.prod(0).mean(),(d[0].sum()*d[1].sum()-d.prod(0).sum())/len(c)/(len(c)-1),d.mean(),e.mean((0,1)),e.prod(0).mean(0)])
        vals.append(v)
        if j==2 and s:
            print(NETS[b],len(vals),'elapsed',round(time.perf_counter()-start,2))
    vals=np.array(vals).reshape(6,3,2,len(m),-1)
    for s,sig in enumerate(SCALES):
        print(sig,'name workM MSE*1e6 bias^2*1e6 bias*1e3, bias*1e3 by band, MSE*1e6 by band. Last 6 bias*1e3 by base.')
        for k,name in enumerate(m):
            v=vals[:,:,s,k]
            print(name,np.round(v.mean((0,1))*[1e-6,1e6,1e6,1e3,1e3,1e3,1e3,1e6,1e6,1e6],3), np.round(v[:,:,3].mean(1)*1000,2))
if __name__=='__main__':compare()
