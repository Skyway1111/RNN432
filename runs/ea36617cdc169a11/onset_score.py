import numpy as np

from law import critical, derivative, stiffness
from onset import LAM, AMP, MODES, SLOPES
from records import load
from scores import Boot,fmt


def roots(values):
    """First increasing crossing on the λ grid, censored one knot beyond either edge."""
    higher=values>=1.
    pos=np.argmax(higher,-1)
    def gather(k):
        return np.take_along_axis(values,k[...,None],axis=-1)[...,0]
    a=gather(pos-1)
    b=gather(pos)
    root=LAM[pos-1]+(LAM[pos]-LAM[pos-1])*(1-a)/np.where(a==b,1,b-a)
    return np.where(~higher.any(-1),LAM[-1]+2.,np.where(pos==0,LAM[0]-2.,root))


def report():
    d,y=load("onsetp"),load("onset")
    np.testing.assert_array_equal(d["seed"],y["seed"])
    print("P4 symmetric cold test. PCG streams",len(y["seed"]),"disabled, sum match errors, arm-steps, lost",fmt(y["info"].sum(0)))
    print("S",fmt(SLOPES),"lambda",fmt(LAM),"modes",*MODES)
    g=(y["z"][...,1,:]-y["z"][...,0,:])/(2*AMP)
    n=len(g)
    bt=Boot(n,2395004)
    grid=np.where(d["h"]==128)[0][0]
    q=g[...,grid]
    avg=q.mean(0)
    estimates=roots(avg.transpose(0,2,1))
    key=bt.w@q.reshape(n,-1)
    pool=key.reshape(-1,*avg.shape).transpose(0,1,3,2)
    boot=roots(pool)
    for i,s in enumerate(SLOPES):
        print("combined slope",s,"roots (stock, drop, double, sham), critical(N,drop,double)",
              fmt(estimates[i]),fmt(d["critical"][i]))
        for j,tag in enumerate(MODES):
            print(tag,"mean gain−1",fmt(avg[i,:,j]-1))
            print(tag,"theory−1",fmt(d["asym"][i,:,j,grid]-1))
            print(tag,"finite−1",fmt(d["finite"][i,:,j,grid]-1))
            bt.show(str(s)+" "+tag+" crossing",estimates[i,j],boot[:,i,j])
        for j in [0,2]:
            e=estimates[i,j]-d["critical"][i,j]
            delta=boot[:,i,j]-d["critical"][i,j]
            limit=1.65 if j==0 else 2.5
            bt.show(str(s)+" "+MODES[j]+" crossing error",e,delta,lt=limit,gt=-limit)
        bt.show(str(s)+" double−stock root",estimates[i,2]-estimates[i,0],boot[:,i,2]-boot[:,i,0],gt=7.5,lt=12.5)
        bt.report(str(s)+" drop smallest gain−1 at λ=6",q[:,i,0,1]-1,gt=.012)
        bt.report(str(s)+" drop−sham λ=8",q[:,i,1,1]-q[:,i,1,3],gt=.012)
        bt.report(str(s)+" N damping λ=8",q[:,i,1,0]-1,lt=0)
        bt.report(str(s)+" N growth λ=14",q[:,i,4,0]-1,gt=0)
        bt.report(str(s)+" double damping λ=14",q[:,i,4,2]-1,lt=0)
    for f in ["asym","finite"]:
        pr=d[f][...,grid].transpose(0,2,1)
        print(f,"grid roots N,drop,double,sham",fmt(roots(pr)))
        u=avg.transpose(0,2,1)[:,:3]
        nmse=np.sum((pr[:,:3]-u)**2)/np.sum((u-1)**2)
        reps=((pr[:,:3]-pool[:,:,:3])**2).sum((1,2,3))/((pool[:,:,:3]-1)**2).sum((1,2,3))
        bt.show("P4 "+f+" gain MSE relative no effect, stock/drop/double",nmse,reps,lt=.18 if f=="asym" else None)
    for i,h in enumerate(d["h"]):
        print("root by horizon",h,fmt(roots(g[...,i].mean(0).transpose(0,2,1))))
    for j,m in [(0,1),(2,2)]:
        fit=estimates[:,j]
        print("root MAE cold, common, constant width least-squares oracle W=4λ/S",
              MODES[j],fmt([abs(fit-d["critical"][:,j]).mean(),abs(fit-fit.mean()).mean(),
                           abs(fit-SLOPES*np.dot(SLOPES,fit)/np.dot(SLOPES,SLOPES)).mean()]))
        s,l=np.meshgrid(SLOPES,LAM,indexing="ij")
        delta=derivative(s,l,m)-stiffness(s.ravel(),l.ravel(),m)
        print("analytic stiffness vs FD max",fmt(abs(delta).max()))


if __name__=="__main__":
    report()
