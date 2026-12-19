"""First 8192 steps on the held cohort, and predicted outcomes before reading truth."""
from primary import *


def describe(cut,mid,pred):
    t = Table()
    for step,x,z in [(512,cut,0),(1024,cut,1)]+[(age,mid,i) for i,age in enumerate(EARLY)]:
        s = x['spec'][:,:,z]
        e = ix('E')
        print('early',step,'N E W P mean native accuracy',
              [round(float(x['task'][:,ix(a),z,0].mean()),5) for a in 'NEWP'])
        for a in 'EW':
            t(f'{step} {a} J(S)',j(s[:,:,0],a))
        t(f'{step} E J(O)',j(s[:,:,3],'E'))
        t(f'{step} E J(max)',j(s[:,:,2],'E'))
        t(f'{step} E teacher group',x['group'][:,e,z,0].mean(1))
        t(f'{step} E peak',peak(s[:,e,0])[:,np.arange(4),[0,0,3,3]].mean(1))
        if step>1024:
            t(f'{step} R J(S)',j(s[:,:,0],'R'))
            t(f'{step} O-only J(S)',j(s[:,:,0],'O'))
    for a in FULL[1:]:
        print('forecast 65536',a,'J S,O,Q,M',j(pred['winner'],a).mean(0).round(6))


if __name__=='__main__':
    with np.load(WORK/'frozen.npz') as z:
        describe(concat(False,N,'scorecut'),concat(False,N,'scoreA1'),z)
