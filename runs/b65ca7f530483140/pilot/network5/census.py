from lab import *
np.set_printoptions(precision=2,suppress=True,linewidth=210)
def two(x):
    t,e=split(x); a,b=x[x<=t],x[x>t]; s=np.sqrt((a.var()*len(a)+b.var()*len(b))/len(x)); return t,abs(b.mean()-a.mean())/(s+1e-9),b.mean()-a.mean(),min(len(a),len(b))
g=np.random.default_rng(1); null=np.percentile([two(g.standard_normal(24))[1] for _ in range(4000)],99.9); print("separation d' that a Gaussian exceeds 0.1% of the time, n=24:",round(null,1))
print("units whose input weight lands in two separate groups by 10,240 (d' over null, gap>.2, at least 3 each side)")
for n in range(5):
    z=np.load(H+f"forks{n}.npz"); W=z["W"][:,-1]; f=[]
    for i in range(16):
        t,dp,gap,m=two(W[:,i].astype(float))
        if dp>null and gap>.2 and m>=3: f.append(f"unit {i}: gap {gap:.2f} d' {dp:.0f} split {m}/{24-m}")
    print("net",n,f, "accuracy sd",z["a"][:,-1].std().round(4))
z=np.load(H+"fresh5.npz"); a,W=z["a"],z["W"]; y=a[:,15:24].mean(1); w=W[:,7,1]; br=w>1.3
print("\nnet 5, 96 shakes: branch of unit 1 at 8,192 vs later accuracy: R2",np.round(1-np.array([y[br].var()*br.sum()+y[~br].var()*(~br).sum()])/(y.var()*96),3)," accuracy by branch",y[br].mean().round(3),y[~br].mean().round(3),"n",br.sum(),(~br).sum())
print("ambiguous 1.0..1.6 at 8192:",((w>1.0)&(w<1.6)).sum(),"of 96"); w0=W[:,3,1].astype(float); print("unit 1 input weight alone at 6,144 -> R2 on later accuracy",round(np.corrcoef(w0,y)[0,1]**2,2),"; accuracy at 6,144 ->",round(np.corrcoef(a[:,3],y)[0,1]**2,2))
