from study import *

def diagnostic(b,j):
    gen=rng(5400030+b,j)
    w=read_model(b)+(.002,.004)[j%2]*gen.standard_normal(432)
    c=contexts(gen,384)
    refs=[]
    for r in range(2):
        obs=[sample(w,cc,64,gen) for cc in np.array_split(c,12)]
        p,g=[np.concatenate(v) for v in zip(*obs)]
        refs.append((p,g))
    low=c[:,5]
    q=free_slots(c)
    first=np.minimum(np.minimum(c[:,0],c[:,1])[:,None],q)
    truth=(refs[0][0]+refs[1][0])/2
    for variant in sys.argv[1:]:
        pred,g,cost=solve(w,c,variant)
        e=(pred-refs[0][0])*(pred-refs[1][0])
        v=cond(pred,c)
        y=cond(truth,c)
        delta=(v-cond(refs[0][0],c))*(v-cond(refs[1][0],c))
        u=c[:,5]
        k=c[:,2]
        widths=np.diff(-edges(c))
        def share(mask):
            return '%4.0f'%(100*(mask*delta).sum()/max(1e-12,delta.sum()))
        def fmt(array):
            return ' '.join('%5.2f'%v for v in array.ravel())
        risk=delta.mean()
        iid=((cond(refs[0][0],c)*(1-cond(refs[1][0],c)))/np.floor(cost[:,:3].sum(1)/2880)).mean()
        print(NETS[b],j,variant,'bias_pct %.3f r %.3f iid %.2f U[-/0:.25/.25:.6/.6:]'%((v-y).mean()*100,np.sign(risk)*np.sqrt(abs(risk))*100,risk/iid),
              *(share(mask) for mask in (u<0,(u>=0)&(u<.25),(u>=.25)&(u<.6),u>=.6)),
              'X-band MSE shares',fmt((e*masses(c)).sum((0,1))/cond(e,c).sum()*100),
              'prefix-before-4 shares',fmt(np.array([(cond(e*(first==i)[:,:,None],c)).sum() for i in range(5)])/cond(e,c).sum()*100))
        if variant=='u4':
            for a in np.argsort(-delta)[:2]:
                print(' worst c',fmt(c[a]),'p/t %.3f/%.3f'%(v[a],y[a]),'by X',fmt((pred[a]-truth[a]).mean(0)),
                      'gerr',fmt(np.sqrt(((g[a]-(refs[0][1][a]+refs[1][1][a])/2).reshape(10,16)**2).mean(1))))
if __name__=='__main__':
    for b in range(6):
        for j in range(2):
            diagnostic(b,j)
