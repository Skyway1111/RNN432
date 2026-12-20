from project import *

def panel(n=256,scales=2):
    for b in range(6):
        z=rng(5450010+b).standard_normal(432)
        c=contexts(rng(5450020+b),n)
        for s in range(scales):
            yield b,s,read_model(b)+SCALES[s]*z,c

def refs(b,s,w,c):
    f=TMP/f'dev_{b}_{s}_{len(c)}.npy'
    if not f.exists():
        r=[]
        for t in range(2):
            g=rng(5450030+b,s,t)
            r.append(np.concatenate([sample(w,block,96,g,gates=False)[0] for block in np.array_split(c,len(c)//32)]))
        np.save(f,r)
    return np.load(f)

def pilot(methods,n=256,scales=2):
    for name,args in methods.items():
        data=[]
        start=time.perf_counter()
        for b,s,w,c in panel(n,scales):
            if name=='s4':
                p,work=reuse(w,c)
            else:
                p,work=estimate(w,c,*args)
            r=refs(b,s,w,c)
            e=p-r
            diff=np.stack([cond(v,c) for v in e])
            mse=np.prod(diff,axis=0)
            fine=cond(np.prod(e,axis=0),c)
            d=diff.mean(0)
            term=c[:,2]==9
            data.append(np.r_[work[:,:3].sum(1).mean(),mse.mean(),fine.mean(),d.mean(),(d.sum()**2-(d*d).sum())/n/(n-1),mse[term].mean(),mse[~term].mean()])
        a=np.array(data).reshape(6,scales,-1)
        for s in range(scales):
            v=a[:,s].mean(0)
            print(name,s,'opsK/mse/fine/bias/bias2/k9/other',np.round(v*[1e-3,1e6,1e6,1e3,1e6,1e6,1e6],2),'bias x1e3 per base',np.round(a[:,s,3]*1e3,2),'sec',round(time.perf_counter()-start,1))
if __name__=='__main__':
    pilot({'s4':(), 's6':(6,), 's8':(8,), 'x2':(4,2), 'x4':(4,4), 'near':(4,1,'near'), 'near2':(4,2,'near'), 'std':(4,1,'std'),'cos':(4,1,'cos'), 'lo':(4,1,'near',[[.25],[.75]]), 'base_lo':(4,1,'equal',[[.25],[.75]])})
    pilot({'near2':(4,2,'near'),'delay1':(4,1,'near',None,1), 'delay2':(4,2,'near',None,1), 'short2':(4,2,'near',None,2), 'full1':(4,1,'near',None,3)})
    pilot({f'full-{n}-{shape}':(4,n,shape,None,3) for n,shape in ((2,'near'),(2,'equal'),(1,'equal'),(3,'near'))})
    pilot({'full4':(4,2,'near',None,3),
       **{f'retain-{m}':(4,2,'near',None,m) for m in range(4,11)},
       **{f'cheap-{n}':(2,n,'near',None,3) for n in range(2,5)}})
