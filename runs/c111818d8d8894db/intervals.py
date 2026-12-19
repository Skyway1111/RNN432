from pathlib import Path
import csv
import numpy as np


root=Path(__file__).resolve().parent
output=(root/"result.txt").read_text().split('AGE 4096')[-1].split('INDEPENDENT INTERVALS')[0]
with (root/"seeds.tsv").open() as f:
    starts=[r for r in csv.DictReader(f,delimiter='\t') if int(r['age'])==4096]
draws=np.vstack([np.arange(128),np.random.default_rng(1906900).integers(128,size=(20000,128))])
def get(col):
    return np.array([float(r[col]) for r in starts])
def avg(col):
    return get(col)[draws].mean(1)
def size(col):
    return np.abs(get(col)[draws]).mean(1)
def pair(col):
    return avg('FP.'+col)+avg('FQ.'+col)
def check(desc,x):
    lo,hi=np.percentile(x[1:],[2.5,97.5])
    line=f'{desc} {x[0]:.6g} [{lo:.6g},{hi:.6g}]'
    assert line in output,line
    print('independent aggregate OK',line)
check('P1 peak/null',size('FP.y')/size('FQ.y'))
check('P1 y/forecast',avg('FP.y')/avg('FP.p'))
check('P2 positive',(get('FA.y')[draws]>0).mean(1))
check('P2 aligned/native',size('FA.y')/size('FN.y'))
check('P2 aligned/balanced',size('FA.y')/size('FB.y'))
check('P3 order choices',avg('FA.chg'))
check('P3 conditional F1',2*avg('FP.H.hit')/(avg('FP.chg')+avg('FP.H.ask')))
check('P4 joint SSE',pair('joint.err')/pair('y2'))
check('P4 joint versus linear',pair('joint.err')/pair('err'))
check('P4 phase ratio',size('Ftune.y')/size('Fzero.y'))
check('P4 choice ratio',avg('Ftune.chg')/avg('Fzero.chg'))
check('P5 C/S',pair('C.err')/pair('S.err'))
check('P5 VC/VS',pair('VC.err')/pair('VS.err'))
check('P5 VC/original',pair('VC.err')/pair('err'))
check('P5 choices cut/sham',avg('Fcut.chg')/avg('Fsham.chg'))
print('Realized Ftune / Fzero total step power',np.percentile((avg('Ftune.movement')/avg('Fzero.movement'))[1:],[2.5,50,97.5]))
print('Realized Ftune / Fzero odd step power',np.percentile((avg('Ftune.oddstep')/avg('Fzero.oddstep'))[1:],[2.5,50,97.5]))
