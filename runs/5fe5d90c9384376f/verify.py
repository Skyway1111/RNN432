"""Replay and score pinned runs from the repository root."""
import sys
import platform
from sim import np, load, rng, supports
from study import STAGE, CURVES, LANDMARKS, methods, verify_screen
from analysis import report, idx, timing, decisions
from audit import law,gradient,torch_update,replay,roundoff,row_gate
from geometry import check
import controls
import effects
import projection
import transplant
import symmetry
import policy
import sensitivity
import halves


def checks():
    import scipy
    import torch
    print(platform.machine(),'Python',platform.python_version(),'NumPy',np.__version__,
          'SciPy',scipy.__version__,'Torch',torch.__version__)
    law()
    gradient()
    torch_update()
    controls.audit()
    verify_screen()
    symmetry.audit()
    for g in STAGE:
        snap=load('train'+g)['snaps']
        cand=snap.reshape(-1,10)
        take=rng(2139981,40+STAGE[g]).choice(len(cand),1024,replace=False)
        check(cand[take])


def remaining():
    # Include the five duration arms outside the primary decision tables.
    f,z=load('predU'),load('trainU')
    fn,zn=methods('U','pred'),methods('U','train')
    for key in CURVES:
        if key not in ('N','P24/1','P24/1536'):
            timing(f,z,fn,zn,key)
            decisions(f,z,fn,zn,key,16384)


def stock_ages():
    for g in STAGE:
        st=load('stock'+g)
        full=load('train'+g)
        np.testing.assert_array_equal(st['seed'],full['seed'][:len(st['seed'])])
        for key in methods(g,'stock'):
            def sides(z,k):
                sl=idx(methods(g,k),key) if key!='native' else -1
                return supports(z['snaps'][:len(st['seed']),:,sl])
            stock=sides(st,'stock')
            fast=sides(full,'train')
            diff=(stock!=fast)
            print('stock all ages',g,key,'winner set differences / total',diff.sum(),diff.size)
            for row in np.argwhere(diff):
                i,t=row[:2]
                print('discrepancy seed, age, stock, fast',st['seed'][i],LANDMARKS[t],stock[tuple(row)],fast[tuple(row)])
                if key=='native':
                    from geometry import mass, regions
                    ages=LANDMARKS[:stock.shape[1]]
                    print('age, native max |ΔW|')
                    errors=abs(st['snaps'][i,:,-1]-full['snaps'][i,:,-1]).max(1)
                    for age,error in zip(ages,errors): print(age,error)
                    for k in sorted({t,len(ages)-1}):
                        a,b=[z['snaps'][i,k,-1] for z in (st,full)]
                        print('native age',LANDMARKS[k],'max |ΔW|',abs(a-b).max())
                        for w in (a,b): print('support, mass',supports(w),mass(regions(w)))


def verify(parts):
    for name in parts:
        print('====',name,'====',flush=True)
        if name=='check': checks()
        elif name=='transplant': transplant.all_groups()
        elif name=='policy': policy.policy()
        elif name=='sensitivity': sensitivity.report()
        elif name=='live': halves.report()
        elif name=='remaining': remaining()
        elif name=='stock_ages': stock_ages()
        elif name=='roundoff': roundoff()
        elif name=='row_gate': row_gate()
        elif name=='project': projection.project()
        elif name=='effects': effects.summarize()
        elif name=='replay':
            for kind in ['pred','train','rep','stock']:
                for g in STAGE: replay(kind+g)
            replay('longU')
        else: report(name[-1],name[:-1])


if __name__=='__main__':
    verify(sys.argv[1:] or ['check','replay',*['train'+g for g in STAGE],
                           'project','effects','transplant','policy','sensitivity',*['rep'+g for g in STAGE],
                           *['stock'+g for g in STAGE],'remaining','stock_ages','roundoff','row_gate','live'])
