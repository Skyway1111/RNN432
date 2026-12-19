"""Leave-one-base-out checks as budget increases."""
from check_design import *
from time import process_time

def fastfold(n,scheme='boost',reps=3,choices=48,count=96):
    N=len(options(0,choices=choices,scheme=scheme)[0])
    local=[base(j,scheme,choices,count) for j in range(n)]
    dims=local[0][3].shape[-1]+2*5*count
    cube=np.empty((N*n,choices,dims),'f')
    held=np.concatenate([x[2] for x in local],1)
    w=np.concatenate([x[0][:,:,-1] for x in local],1)
    print('n',n,'GiB',cube.nbytes/2**30,flush=True)
    for amp,beta in [(.4,.3),(.75,.2),(.2,.5)]:
        scores=[]
        seen=[]
        t=process_time()
        for i in range(6):
            for j,rows in enumerate(local):
                cube[j*N:(j+1)*N]=featuremat(rows,i,amp,beta)
            for b in range(reps):
                q=pick(cube,2424500+b,passes=6)
                ww=w[q,np.arange(len(q))]
                r=held[q,np.arange(len(q))]
                y=np.einsum('r,rabc->abc',ww/ww.sum(),r)
                scores.append(y[i])
                seen.append(y[np.arange(6)!=i])
        def loss(x):return np.round((x*x).mean((0,2))*312.5*n,3)
        z=np.stack(scores)
        print(amp,beta,'dev hold',loss(z),'center',loss(z-z.mean(-1,keepdims=True)),'seen',loss(np.concatenate(seen)),
           'by base',np.round((z*z).reshape(6,-1).mean(1)*312.5*n,3),'cpu',round(process_time()-t,1),flush=True)
if __name__=='__main__':
    for value in sys.argv[1:]:
        fastfold(int(value))
