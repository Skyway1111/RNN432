"""Preregistered success criteria. Ratios below one favor the numerator."""
import csv
from study import OUT

def load(name):
    with (OUT/(name+'.tsv')).open() as f:
        return {(a['suite'],a['scale'],int(a['level']),a['measure'],a['method'],a['relative_to']):
                tuple(float(a[v]) for v in ('value','lo','hi')) for a in csv.DictReader(f,delimiter='\t')}

def decide():
    primary=load('joint')
    other=load('broader')
    scales=('.002','.004')
    def results(m,cs,levels=range(9),target='bases',sigmas=scales,table=primary):
        return [k for k in levels if all(table[target,s,k,'risk',m,c][2]<1 for s in sigmas for c in cs)]
    def show(label,levels):
        print(label.ljust(39),','.join(map(str,levels)) or '-')
    print('k passing the simultaneous upper bound at both scales')
    p1=results('line',('dense','warm64'))
    p2=results('sweep',('dense','warm32'))
    arc=results('sweep',('dense','warm32'),target='example',sigmas=scales[:1])
    high=results('sweep',('line','stagger'),range(6,9))
    show('P1 line vs dense and warm FP64',p1)
    show('P2 sweep vs dense and warm FP32',p2)
    show('   example .002 alone',arc)
    show('   high caps vs line and stagger',high)
    show('   also passing both iid tests',sorted(set(high)&set(p2)))
    p3=all(primary['bases',s,8,'conditional','sweep',c][2]<threshold
           for s in scales for c,threshold in [('stagger',.65),('three',1.)])
    p4=[primary['bases',s,8,'capture','first','lead'][1]>1.15 for s in scales]
    print('P1',len(p1)>=6 and max(p1)>=6,'P2',len(p2)>=4 and max(p2)>=6 and len(arc)>=2,
          'P3',p3,'P4 .002',p4[0],'P4 .004',p4[1])
    print('k   scale    line/dense     line/warm64   sweep/dense    sweep/warm32   example/dense  example/warm32')
    for k in range(9):
        for s in scales:
            def pair(m,c,base='bases'):
                if base=='example' and s=='.004':return ''
                x,_,y=primary[base,s,k,'risk',m,c]
                return f'{x:.3f} ({y:.3f})'.ljust(15)
            print(k,' ',s,'   ',''.join([pair('line','dense'),pair('line','warm64'),pair('sweep','dense'),
                    pair('sweep','warm32'),pair('sweep','dense','example'),pair('sweep','warm32','example')]).rstrip(),sep='')
    print('Point estimates with joint upper bounds in parentheses. Remaining primary ratios')
    for (base,s,k,kind,m,c),v in primary.items():
        if kind=='risk' and c not in ('line','stagger'):continue
        print(k,s,kind,m+'/'+c,' '.join(f'{x:.6g}' for x in v))
    print('Broader family, common k where all listed upper bounds < 1')
    for target in ('bases','ordinary','2160041'):
        for m,cs in (('line',('dense','warm64')),('line',('warm32',)),('sweep',('dense','warm32')),
                     ('sweep',('active',)),('sweep',('cold32',)),('sweep',('worst32',)),('sweep',('fastest32',)),
                     ('sweep',('line','stagger')),('sweep',('refined',)),('sweep',('lattice',)),
                     ('sweep',('stagger2','lattice2'))):
            show(target+' '+m+' vs '+'+'.join(cs),results(m,cs,target=target,table=other))
    show('ordinary clean sweep vs dense+warm32',results('sweep',('dense','warm32'),target='ordinary',
                                                        sigmas=('clean',),table=other))

if __name__=='__main__':decide()
