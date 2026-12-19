"""Development only. Real ordinary trajectories and deterministic sign forecasts."""
from pulse import *
import sys

def predicted_support(path, t):
    w = path[:,:4,t//64-1]
    return signed_inputs(w), supports(w), w


def check_development(n):
    z = metadata(1959800,1960000)
    sel = np.r_[np.flatnonzero(z['conflict']),np.flatnonzero(~z['conflict'])][:n]
    z = take(z,sel)
    raw = sample(z,['both','both'],[12.,24.],'.cache/dev',n=4)
    for i,s in enumerate((12.,24.)):
        yt = supports(raw['snaps'][:,:,4*i:4*i+4])
        w,noise = initial(z,s)
        true = yt[:,-1]
        contrast = (true==0)@CONTRAST
        print('scale',s,'n',len(w),'signed counts',np.unique(contrast,return_counts=True))
        for block in [16,4]:
            pred,cross = integrate(w,noise,8192,block)
            print('block',block,'labels at t vs 16384')
            for t in (1024,1536,2048,3072,4096,6144,8192):
                print(' t',t,end=' ')
                for sign in predicted_support(pred,t)[:2]:
                    d=(sign==0)@CONTRAST
                    m=d!=0
                    print('switch n, accuracy, accuracy on switches, signed effect, MSE incl all',
                          m.sum(),np.round([(sign==true).mean(),(sign[m]==true[m]).mean(),
                          np.sign(d[m])@contrast[m]/max(1,m.sum()),np.mean((d-contrast)**2)],4),end=' ')
                print()
            positions = [np.flatnonzero(TIMES==t)[0] for t in (512,1024,1536,2048,3072,4096,6144,8192)]
            for pos in positions:
                n0 = TIMES[pos]//64-1
                err = pred[:,:,n0] - raw['snaps'][:,pos,4*i:4*i+4]
                print('t',TIMES[pos],'pred vs local signed, local vs final, MAE weights vs true',
                      (supports(pred[:,:,n0])==yt[:,pos]).mean(),(yt[:,pos]==true).mean(),
                      np.round(np.quantile(abs(err),[.5,.9,.99]),4))
            print('cross count,last median abs error and no-censor agreement against 4096')
            a=raw['change'][:,4*i:4*i+4,0]
            f=cross[:,:,0]
            print((a>0).sum((0,1)),np.median(abs(np.where(f==0,4096,np.minimum(f,4096))-np.where(a==0,4096,a)),(0,1)),
                  ((a>0)==((f>0)&(f<=4096))).mean((0,1)))

if __name__=='__main__':
    check_development(int(sys.argv[1]))
