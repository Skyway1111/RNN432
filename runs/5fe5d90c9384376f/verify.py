"""Replay and score pinned runs from the repository root."""
import sys
import platform
from sim import np, load, rng
from study import STAGE, verify_screen
from analysis import report
from audit import law,gradient,torch_update,replay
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


def verify(parts):
    for name in parts:
        print('====',name,'====',flush=True)
        if name=='check': checks()
        elif name=='transplant': transplant.all_groups()
        elif name=='policy': policy.policy()
        elif name=='sensitivity': sensitivity.report()
        elif name=='live': halves.report()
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
                           *['stock'+g for g in STAGE],'live'])
