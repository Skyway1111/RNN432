"""Window test of late specialization. Fresh crossing panels shared across epochs."""
from crossing import *
from crossover import SEQUENCE
from paired import Table


def run():
    q=load(ROOT/'window_obs.npz')
    arms=SEQUENCE+('CC','DD')
    np.testing.assert_array_equal(q['arms'],arms)
    out=[]
    for g in range(0,len(q['features']),GROUP):
        d=load(file('window',g))
        main=load(file('main',g))
        add=main['w'][:,[MAIN.index(a) for a in 'CD'],-1]
        ws=np.concatenate((d['w'][:,:,-1],add),axis=1)
        for i,w in enumerate(ws):
            rng=np.random.default_rng([TEST+g+i,7])
            x=rng.normal(size=(4096,10))
            x=x[x[:,:9].max(1)>0]
            rotation=rng.integers(1,10)
            gates=q['features'][g+i,:,9]
            out.append([probe(unpack(z),x,int(e),rotation,True) for z,e in zip(w,gates)])
        print('window function',g+len(ws),'CPU',process_time())
    put(ROOT/'window_function.npz',arms=np.array(arms),data=np.stack(out),keys=np.array(KEYS+('std',)))


def report():
    z=load(ROOT/'window_function.npz')
    arms=list(z['arms'])
    keys=list(z['keys'])
    print('P3 window function',*keys)
    for k,row in zip(arms,z['data'].mean(0)):
        print(k,row.round(5))
    t=Table(len(z['data']),BOOT+7)
    for key in ('elastic','std','share','dominant','gated','gains','recruit','natural','below','above'):
        d=z['data'][:,:,keys.index(key)]
        def effect(a,b):return d[:,arms.index(a)]-d[:,arms.index(b)]
        for a,b in [('ND','NC'),('CD','DC'),('DN','CN'),('DU','CU'),('DD','CC')]:
            lo,hi=-np.inf,np.inf
            if key=='elastic':
                if a=='ND':lo=.02
                if a=='CD':lo=0
                if a in ('DN','DU'):lo,hi=-.03,.03
            if key=='std':
                if a=='ND':hi=-.7
                if a=='DN':lo,hi=-.6,.6
            t.add(a+'−'+b+' '+key,effect(a,b),lo,hi)
        t.add('late minus early '+key,effect('ND','NC')-effect('DN','CN'),0 if key=='elastic' else -np.inf)
    t.report()


if __name__=='__main__':dict(score=run,report=report)[sys.argv[1]]()
