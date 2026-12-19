"""Matched rows and a nearby measured device budget. The update clock changes."""
from cohort import *
from paired import Table
from time import process_time

CLOCK=(2048,4096,8192)
ARMS=('C','D','N','A','B','F','L','D*1.75','D*2')
KIND=('hit','wrong-max','wrong-third')


def assess(pilot=False):
    out=[]
    for g in range(0,1 if pilot else COUNT,GROUP):
        z=load(file('main',g))
        for j,w in enumerate(z['w'][:2 if pilot else GROUP]):
            x=np.random.default_rng([TEST+j+g,13]).normal(size=(4096,10))
            rivals=(-x).argsort(1)[:,[1,0,2]]
            def run(t,a):
                step=int(t*(float(a.split('*')[1]) if '*' in a else 1))
                v=unpack(w[MAIN.index(a[0]),TICKS.index(step)])
                p=field.states(v,x)[1].argmax(1)
                return (p[:,None]==rivals).mean(0)
            out.append([[run(t,a) for a in ARMS] for t in CLOCK])
        print('work',len(out),'CPU',process_time())
    if pilot:print(np.array(out).shape)
    else:put(ROOT/'work.npz',arms=ARMS,keys=KIND,data=np.stack(out),steps=CLOCK)


def report():
    z=load(ROOT/'work.npz')
    np.testing.assert_array_equal(z['arms'],ARMS)
    speed=np.loadtxt(ROOT/'throughput.txt')
    assert speed.shape==(15,8)
    t=Table(len(z['data']),BOOT+50)
    print('Equal work, exploratory. Device cost per model step microseconds N D half A B C F L')
    print('median',np.median(speed,0))
    for key,factor in [('N',1),('half',1.75),('half',2)]:
        ratio=speed[:,0 if key=='N' else 2]*factor/speed[:,5]
        print(key,'relative steps',factor,'cost vs C, empirical 10/50/90',np.quantile(ratio,[.1,.5,.9]))
    for h,steps in enumerate(CLOCK):
        q=z['data'][:,h]
        for j,a in enumerate(ARMS):
            print(steps,a,q[:,j].mean(0).round(6))
            if j:
                for k,name in enumerate(KIND):t.add(f'{steps} {a} minus C {name}',q[:,j,k]-q[:,0,k])
        t.add(f'{steps} D*1.75 beats C',q[:,-2,0]>q[:,0,0])
    t.report()


if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:assess(sys.argv[1]=='pilot')
