"""Primary outcomes and alternatives through 65,536 updates."""
from cohort import *
from paired import Table


def main(repeat=False):
    d=load(ROOT/('main_rep.npz' if repeat else 'main_res.npz'))
    n=len(d['data'])
    labels=list(d['arms'])
    assert tuple(labels)==MAIN
    keys=list(d['keys'])
    ages=list(d['steps'])
    table=Table(n,BOOT+3)
    print('P3 n',n,'independent assay repeat',repeat)
    def take(time,name,key='hit'):
        return d['data'][:,ages.index(time),labels.index(name),keys.index(key)]
    def delta(time,a,b,key='hit'):
        return take(time,a,key)-take(time,b,key)
    print('Arm hit fraction by step',*ages)
    for arm in labels:
        print(f'{arm:5}',np.round([take(t,arm).mean() for t in ages],6))
    print('At 512 agreement with C; and at 65536 positive fraction, pulse RMS, best threshold error, increment RMSE, self, max and third mistakes, mean score SD')
    for arm in labels:
        print(f'{arm:5}',np.round([take(512,arm,'sameC').mean()]+[take(65536,arm,k).mean() for k in
              ('positive','pulse','threshold','inc','self','wrong1','wrong3','std')],6))
    for a,b,lo in [('C','D',.01),('C','N',0),('A','B',-np.inf),('A','N',-np.inf),
                   ('D','L',-np.inf),('C','F',-np.inf),('C','D/C',-np.inf)]:
        table.add(f'4096 accuracy {a} - {b}',delta(4096,a,b),lo)
        table.add(f'4096 fraction {a} wins {b}',delta(4096,a,b)>0)
    table.add('512 same C choices v−m from D',delta(512,'DC','CD','sameC'),.09)
    table.add('512 same C choices DC−D/C',delta(512,'DC','D/C','sameC'),-.03,.03)
    table.add('512 same C choices m−v from N',delta(512,'CN','NC','sameC'),.01)
    table.add('8192 accuracy DC−CD',delta(8192,'DC','CD'),.02)
    table.add('8192 accuracy DC−C',delta(8192,'DC','C'),.005)
    table.add('8192 accuracy DC−D/DC',delta(8192,'DC','D/DC'))
    if not repeat:table.add('2048 accuracy A−B',delta(2048,'A','B'),.005)
    table.add('65536 E positive D−C',delta(65536,'D','C','positive'),.05)
    table.add('65536 pulse RMS C−D',delta(65536,'C','D','pulse'),.08)
    table.add('65536 self inhibition D−C',delta(65536,'D','C','self'),.03)
    table.add('65536 accuracy D−C',delta(65536,'D','C'),-.015,.015)
    for k in ['positive','pulse','threshold','self','inc','wrong1','wrong3','ce','std']:
        for a,b in [('D','C'),('N','C'),('H','C'),('DC','CD'),('D/C','C'),('D','L')]:
            table.add(f'65536 {k} {a}−{b}',delta(65536,a,b,k))
    table.report()
    if repeat: return
    for a,b in [('N','U'),('D','C'),('D','L'),('A','B'),('C','H'),('D/C','C'),('CN','NC'),('DC','CD')]:
        print(a,b,'age switch fractions E sign, E id, pulse+, sender, margin gap>.1 both and different, sign positive odds')
        for t in ages[2:]:
            strong=(take(t,a,'gap')>.1)&(take(t,b,'gap')>.1)
            v=delta(t,a,b,'positive')
            print(t,np.round([np.mean(delta(t,a,b,k)!=0) for k in ('positive','gate','pulseplus','sender')]+
                             [np.mean(strong&(v!=0)),(v>0).mean(),(v<0).mean()],5))
    for a,b in [('D','C'),('N','U'),('D','L'),('C','H')]:
        for key in ('positive','gate','pulseplus','sender'):
            table.add(f'65536 {key} diff {a} vs {b}',delta(65536,a,b,key)!=0)
    # Conditioning on post-intervention margins is only a sensitivity check.
    a,b='D','C'
    for k in ('positive','gate','pulseplus','sender'):
        table.add(f'65536 {k} D:C vs independent N:U',
                  (delta(65536,a,b,k)!=0).astype(float)-(delta(65536,'N','U',k)!=0))
    for t in ages:
        for key in ('positive','pulseplus','sender'):
            for a in ('C','D'):
                table.add(f'{a} at {t} same {key} as 65536',take(t,a,key)==take(65536,a,key))
    table.report()
    print('Mean natural gap-opening derivative, median, negative fraction, abs margin and SD at tie, grouped by age then 12 / 23')
    for j,t in enumerate((1024,4096,16384,65536)):
        for i,a in enumerate(d['selected']):
            print(t,a,d['slope'][:,j,i].mean(0).round(5).ravel())
        for a,b in [('D','C'),('A','B'),('C','H')]:
            q=d['slope'][:,j,list(d['selected']).index(a)]-d['slope'][:,j,list(d['selected']).index(b)]
            for idx,k in enumerate(('12','23')):
                table.add(f'{t} slope {k} {a}−{b}',q[:,idx,0])
                table.add(f'{t} abs intercept {k} {a}−{b}',q[:,idx,3])
    table.report()
    for a in labels:
        nwrong=take(65536,a,'Cwrong').sum()
        print(a,'65536 agreement C, exact C error retained, fraction any error given C error',
              np.array([take(65536,a,'sameC').mean(),nwrong/(1-take(65536,'C')).sum(),
                        take(65536,a,'confC').sum()/(1-take(65536,'C')).sum()]).round(6))
    v=delta(65536,'D','C','positive')
    print('D minus C sign counts negative,zero,positive',np.bincount(v.astype(int)+1,minlength=3))
    print('Opposite transitions D− C+ starts',INIT+np.flatnonzero(v<0))


if __name__=='__main__':
    main()
    main(True)
