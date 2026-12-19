"""Actual score channels and final-gate clamps around the runner-up transition."""
from crossing import *
from paired import Table,display


def report(data,arms,seed,primary=False):
    t=Table(len(data),seed)
    keys=list(KEYS)
    print('n',len(data),'raw arm averages',*KEYS)
    for arm,x in zip(arms,data.mean(0)): print(arm,x.round(6))
    # Set up the prespecified contrasts before conditioning on the measured sign.
    q=dict(zip(KEYS,np.moveaxis(data,-1,0)))
    q['cost']=(q['below']+q['above'])*.5
    q['alt']=(q['belowRest']+q['aboveRest'])*.5
    q['specific']=q['cost']-q['sham']
    q['specificNatural']=q['natural']-q['shamNatural']
    q['excess']=q['cost']-q['alt']
    q['total']=q['gains']+q['recruit']
    for a,b in [('D','C'),('D/C','C'),('N','C'),('H','C'),('A','B'),('DC','CD'),('D','L')]:
        if a not in arms or b not in arms: continue
        for k in ('share','dominant','max','elastic','gated','cost','specific','alt','natural','specificNatural',
                  'old','new','gains','recruit','total'):
            lo,hi=-np.inf,np.inf
            if a=='D' and b=='C' and primary:
                lo={'share':.025,'dominant':.04,'elastic':0,'cost':.01}.get(k,lo)
                if k=='natural':hi=0
            t.add(a+'−'+b+' '+k,q[k][:,arms.index(a)]-q[k][:,arms.index(b)],lo,hi)
    t.report()
    pair=[arms.index(a) for a in ('D','C')]
    q={k:v[:,pair] for k,v in q.items()}
    p=q['positive']
    def conditional(x,p):return (t.w@(x*p).sum(1))/(t.w@p.sum(1))
    for k in ('dominant','share','cost','specific','alt','excess','natural','specificNatural',
              'gains','recruit','total','old','new'):
        x=q[k]
        pos=conditional(x,p)
        neg=conditional(x,1-p)
        lo={'dominant':.9,'cost':.30,'specific':.15,'excess':.20}.get(k,-np.inf) if primary else -np.inf
        display('E+ pooled D,C '+k,pos,lo)
        lo=-.05 if primary and k=='cost' else -np.inf
        hi={'dominant':.15,'cost':.05}.get(k,np.inf) if primary else np.inf
        display('E− pooled D,C '+k,neg,lo,hi)
        display('E− less E+ '+k,neg-pos,.2 if primary and k=='natural' else -np.inf)
        diff=p[:,0]-p[:,1]
        t.ratio('E+ less E− at switches '+k,(x[:,0]-x[:,1])*diff,abs(diff))
    t.report()
    for j,a in enumerate(('D','C')):
        wrong=p[:,j]!=q['dominant'][:,j]
        print(a,'E+ misses dominance and converse',(p[:,j]*wrong).sum(),((1-p[:,j])*wrong).sum(),
              'starts',INIT+np.flatnonzero(wrong))
    d=q['cost'][:,0]-q['cost'][:,1]
    print('D−C crossing cost percentiles',np.quantile(d,[0,.1,.5,.9,1]),
          'largest reversal and positive',INIT+d.argmin(),INIT+d.argmax())


def main():
    for path in ('crossing_obs','crossing_repeat'):
        z=load(ROOT/(path+'.npz'))
        np.testing.assert_array_equal(z['keys'],KEYS)
        print('P3 causal clamp',path)
        report(z['data'],list(z['arms']),BOOT+8,True)


if __name__=='__main__':main()
