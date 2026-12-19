"""Inspect the largest signed mass forecast error after seeing the primary outcomes."""
import numpy as np

from design import atoms
from engine import pairs
from experiment import PAIRS
from run import block,starts


def main():
    largest=(-1.,)
    for j in starts('primary'):
        p=block('primary','forecast',j)
        o=block('primary','observe',j)
        error=abs(p['forecast'][:,:,0]-o['paired'][:,:,1,0])
        i,r=np.unravel_index(error.argmax(),error.shape)
        if error[i,r]>largest[0]:
            largest=(error[i,r],int(p['idx'][i]),r,p['state'][i,0],p['w'][i],
                     o['weights'][i,:,:,1],p['forecast'][i,:,0])
    err,i,r,initial,mean,w,f=largest
    a,b=PAIRS[i%3]
    result=pairs(*w[r]).sum(1)
    k=(result[2:,a,b]+result[2:,b,a]).argmax()
    print('Largest signed forecast error, post hoc')
    print('index',i,'pair',a,b,'panel',int(r),'error',err,'ray',int(k))
    for label,y in [('cut',initial),('predicted',mean)]:
        m,z,_=atoms(y)
        print(label,'mass',m[k],'scores',z[k])
    for j,(u,v) in enumerate(w):
        x=pairs(u,v).sum(1)
        scores=np.stack([atoms(y)[1][k] for y in (u,v)])
        print('panel',j,'forecast',f[j],'D',(x[:,b,a]-x[:,a,b]).sum(),
              'D shared ray',x[2+k,b,a]-x[2+k,a,b],'minus,plus scores',scores.ravel())


if __name__=='__main__':
    main()
