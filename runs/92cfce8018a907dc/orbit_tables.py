from collections import defaultdict
from transfer import BILL,PAIR,PLAIN
import summarize as sm
from summarize import *
from risk_tables import key
from risk import REFERENCE,BUDGETS

def main():
    x=load('orbit')
    def calc(d):
        v=d['v']
        tags=['inner','equal2','both2','light2','outer2','equal4','both4','light4','outer4']
        results={k:d[k+'_gain']/v for k in tags}
        results['pair 2 x cost']=2*d['hits2']/v
        results['pair 4 x cost']=4*d['hits4']/v
        results['light2 center']=d['light2_center']
        results['light2 whole']=d['light2_gain']/d['total']
        results['pair 2 offset']=d['hits2_offset']
        results['pair 4 offset']=d['hits4_offset']
        return results
    m=calc({k:means(v)[1:] for k,v in x.items()})
    band('Equal-mass orbits, fixed gains, one order sampled per draw',m,calc({k:bootstrap(v) for k,v in x.items()}))
    p=calc({k:bybase(v) for k,v in x.items()})
    print('Per base, fixed conditional variance reductions')
    print('sigma  base       '+' '.join(f'{k:>10s}' for k in list(p)[:9]))
    for s in (0,1,2):
        for b,name in enumerate(BASES):
            print(f'{SCALES[s]:.3f} {name:10s}',*(f'{p[k][b,s]:10.6f}' for k in list(p)[:9]))


def fresh():
    truth={}; trials=defaultdict(dict)
    for row in rows('transfer_truth'):
        truth[key(row)]=float(row[3])/REFERENCE
        for tag,val in zip(('v','total','gain','center','pair','anti','dpair','danti'),row[4:],strict=True):
            trials[tag][key(row)]=float(val)
    def grid(d):
        a=np.zeros((6,J+1,3))
        assert len(d)==6*J*2
        for k,v in d.items():
            a[k]=v
        return a
    def agg(d):
        return means(d)[1:]
    def calc(d):
        v=d['v']
        return {'light2 conditional':d['gain']/v,'light2 whole':d['gain']/d['total'],
                'light2 centered':d['center'],'light2 work within':BILL/FWD*(1.-d['gain']/v),
                'light2 work whole':BILL/FWD*(1.-d['gain']/d['total']),
                'rank pair vs 2iid':d['pair']*2/v,'z pair vs 2iid':d['anti']*2/v,
                'rank pair / z pair':d['pair']/d['anti'],'rank pair offset':d['dpair'],'z pair offset':d['danti']}
    values={k:grid(v) for k,v in trials.items()}
    band('Fresh directions, paired rank versus z antithetic conditional risk',calc({k:agg(v) for k,v in values.items()}),
         calc({k:bootstrap(v) for k,v in values.items()}))
    p=grid(truth)
    noise=p*(1.-p)/(REFERENCE-1)
    print('Fresh direct accuracy',agg(p),'reference noise',agg(noise))
    squared=defaultdict(dict)
    counts={}
    for row in rows('transfer_pred'):
        method,cap,method2,n=row[3:7]
        k=key(row)
        tag=(int(cap),method,method2)
        counts[tag]=int(n)
        squared[tag][k]=((np.array(row[7:],float)-p[k])**2).mean()-noise[k]
    emp={};boot={};per={}
    for tag,d in squared.items():
        cap,mode,name=tag
        denom=noise*REFERENCE/(cap//FWD)
        a=grid(d)
        label=f'{cap//100000} {mode} {name} {counts[tag]}'
        emp[label]=agg(a)/agg(denom)
        boot[label]=bootstrap(a)/bootstrap(denom)
        per[tag]=bybase(a)[:,1:]/bybase(denom)[:,1:]
    band('Fresh directions, full MSE / matched iid by budget, generator and count',emp,boot)
    for cap in BUDGETS:
        tags=[key for key in per if key[0]==cap]
        print('Budget',cap,'scale base '+' '.join(f'{m+"_"+t:>11s}' for b,m,t in tags))
        for s in (1,2):
            for b,t in enumerate(BASES):
                print(f'{SCALES[s]:.3f} {t:9s}',*(f'{per[tag][b,s-1]:11.5f}' for tag in tags))


if __name__=='__main__':
    sm.ROOT=DIR/sys.argv[1]
    for task in sys.argv[2:]:
        globals()[task]()
