from spec import *
from scipy.special import softmax

def display(age):
    s=read(f'dev0_{age}')['s'].astype(float)
    j,peak=address(s[:,0])
    a,r,o=split(s[:,0])
    print('development',age,'n',len(s),'above cut',(peak>=100).sum())
    print('i   s      a    c  -O9   M_old   v_rms   gH       gI    gN   fracNear    fracExcluded   fracFarL2  fracCoarse  meanGap')
    for i,(t,k) in enumerate(zip(s,j)):
        if peak[i]<45 and i>3:
            continue
        x=np.random.default_rng(DEV+100+i).standard_normal((65536,10))
        h=np.zeros((len(x),16))
        for l in x.T:
            h=np.maximum(l[:,None]*a[i]+h@r[i].T,0)
        z=h@o[i].T
        p=softmax(z,1)[:,9]
        L=z[:,:9].mean(1)-z[:,9]
        d=x[:,-1]-x[:,:9].max(1)
        H=d>0
        I=(x[:,:9]>x[:,9,None]).sum(1)==1
        g=(p-I)*h[:,k]
        den=np.sqrt(t[2,416+k])
        c=o[i,:9,k].mean()-o[i,9,k]
        ss=lambda m:g[m].sum()/len(x)
        vals=[peak[i],a[i,k],c,-o[i,9,k],o[i,:9,k].mean(),den,ss(H),ss(I),ss(~(H|I)),ss(H&(d<=.1))/ss(H),ss(H&(z.argmax(1)!=9))/ss(H),(L[d>.1]**2).sum()/(L[H]**2).sum(),np.mean(H & (z.argmax(1)==9))/np.mean(H),np.average(d[H],weights=g[H])]
        print(i,*['%8.4g'%v for v in vals])
for age in AGES[1:]:
    display(age)
