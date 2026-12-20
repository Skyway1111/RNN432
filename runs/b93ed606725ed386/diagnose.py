"""Descriptive mechanism checks, distinct from the simultaneous registered tests."""
from score import *

def interval(rows):
    return [rows[0],*np.quantile(rows[1:],[.025,.975])]

def main(path):
    with np.load(path) as f: z=dict(f)
    names=list(z['names'])
    a=measures(z)
    b=bootstrap()
    p,y0,y1,price=np.moveaxis(z['continuous'],-1,0)
    e=p-.5*(y0+y1)
    n=p.shape[1]
    u=(e.sum(1)**2-(e*e).sum(1))/(n*(n-1))
    print('DESCRIPTIVE point and 95% percentile across directions conditional on bases, raw units.')
    print('Ideal continuous D², Bernoulli variance, equivalent dense iid MAC, mean cost one 240 placement shared node')
    delta=b@u
    v=b@a['var']
    shared=b@(a['work'][:,0]/80)
    print(fmt([*interval(delta),*interval(v),*interval(2880*v/delta),*interval(shared)]))
    print('Matched discrete-grid projection vs exact-law projection. Rule. D², O², 2E[DO], total risk minus ideal continuous D², fraction of total risk assigned to quadrature by splitting covariance equally.')
    for name in ('base','R','T','RT','sparse','F','opposite','degree5','degree7','compact'):
        j=names.index(name)
        d,o,m,t=[b@a[k][:,j] for k in ('d','o','mix','total')]
        print(name,fmt([*interval(d),*interval(o),*interval(m),*interval(t-delta),*interval((o+.5*m)/t)]))
    print('Comparison against baseline at arithmetic price. Total work-risk ratio, fraction of raw risk saved if replacing grid with continuous projection (same for every grid comparator), observed vs required change in ideal-projection RMS to equal iid at own cost.')
    for j,name in enumerate(names):
        ratio=(b@a['total'][:,j])*(b@a['work'][:,j])/((b@a['total'][:,0])*(b@a['work'][:,0]))
        print(name,fmt([*interval(ratio),1-u.mean()/a['total'][:,j].mean(),np.sqrt(u.mean()/a['iid'][:,j].mean())]))
    # Account for activity in each of two disjoint U signs without treating their errors as independent.
    print('Physical shifts due to refinement split by U sign: method, negative and positive mean shift, shift MSEs, 2cross, contribution to outer MSE reduction by side and sum.')
    mask=z['x'][:,0]<.5
    ref=a['O'][:,0]
    for j,name in enumerate(names):
        if name not in ('negative','positive','F','R','T','RT','sparse','compact','opposite'): continue
        dq=z['q'][j]-z['q'][0]
        neg=a['gn']@(dq*mask)
        pos=a['gn']@(dq*(~mask))
        end=a['O'][:,j]
        np.testing.assert_allclose(neg+pos,end-ref,atol=5e-15,rtol=0)
        gneg=-cross(neg,ref+end)
        gpos=-cross(pos,ref+end)
        np.testing.assert_allclose(gneg+gpos,square(ref)-square(end),rtol=0,atol=1e-15)
        print(name,fmt([neg.mean(),pos.mean(),square(neg).mean(),square(pos).mean(),2*cross(neg,pos).mean(),gneg.mean(),gpos.mean(),(gneg+gpos).mean()]))
    print('Direction-level cancellation: method, opposite signs D and O agreeing in both halves, same signs agreeing in both, rest unresolved; net risk below both components, counts against both independent halves')
    for j,name in enumerate(names):
        d,o,t=[a[k][:,j] for k in ('D','O','T')]
        opp=np.count_nonzero(np.all(d*o<0,axis=1))
        same=np.count_nonzero(np.all(d*o>0,axis=1))
        below=np.count_nonzero(np.all(abs(t)<np.minimum(abs(d),abs(o)),axis=1))
        print(name,opp,same,N-opp-same,below)
    print('Sensitivity of matched-grid estimates: half 0, half 1 ordinary MSE, corrected MSE (total, O, D).')
    for j,name in enumerate(names):
        if name not in ('base','R','T','RT','sparse','negative','positive','F'): continue
        print(name,fmt([[*np.mean(a[k][:,j]**2,0),square(a[k][:,j]).mean()] for k in ('T','O','D')]))


def stratified(path):
    with np.load(path) as f: z=dict(f)
    a=measures(z)
    print('Stratified physical control at projection price. n rounds/cell if uniform, uniform and absolute-mass variances, both MSEs, bias-only / matched iid, mass-allocation / matched iid, mass-allocation / projection MSE, mean fraction spent.')
    for price in (2880,4140):
        print('Per actual direct decision',price)
        for j,(name,row) in enumerate(zip(z['names'],z['q'])):
            active=row!=0
            weight=(abs(row[active,None])*z['mass'][active]).ravel()
            budget=a['work'][:,j]
            count=((budget-32768)//(1680*price)).astype(int)
            equal=count//len(weight)
            assert equal.min()>=1
            extra=(count[:,None]-len(weight))*weight/weight.sum()
            m=1+np.floor(extra).astype(int)
            for i,left in enumerate(count-m.sum(1)):
                assert 0<=left<len(weight)
                m[i,np.argsort(m[i]-extra[i],kind='stable')[:left]]+=1
            np.testing.assert_array_equal(m.sum(1),count)
            spent=32768+m.sum(1)*1680*price
            assert np.all(spent<=budget)
            v=z['bern'][:,active].reshape(len(m),-1)*weight**2/1680
            var0=(v.sum(1)/equal).mean()
            var1=(v/m).sum(1).mean()
            o=a['o'][:,j].mean()
            iid=a['iid'][:,j].mean()
            print(name,fmt([equal.mean(),var0,var1,o+var0,o+var1,o/iid,(o+var1)/iid,(o+var1)/a['total'][:,j].mean(),(spent/budget).mean()]))

if __name__=='__main__':
    folder=TMP if len(sys.argv)>1 else HERE
    main(folder/"measurements.npz")
    stratified(folder/'measurements.npz')
    stratified(folder/'lower.npz')
