"""Recount from committed evidence, replay selected paths, or repeat the complete experiment."""
import argparse
import io
from contextlib import redirect_stdout

import check
import follow
import pack
import positive
import replay
import report
import study
from experiment import *


SENSITIVITY = 'e74303c3fae1c10dd21884ba247e6ed6e09f951f:runs/6fce86ad21e64a90/evidence.npz'
PRIOR_SHA = 'b20d343fc8bc5bfb1d44c808857863779fd45fb14062d88f0efc3d93bf2ab343'
FORECAST_SHA = '5b5d4d760a9b63d247f1a63d3e65f89aea899fc1b622b513c8eb25a491445391'
ALT_ARMS = ARMS
N_LATE, N_LATER, N_ALT = 384, 96, 112


def dev(path):
    dev = path/'dev.npz'
    if not dev.exists():
        with dev.open('wb') as f:
            subprocess.run(['git','show',SENSITIVITY],stdout=f,check=True)
    assert hashlib.sha256(dev.read_bytes()).hexdigest()==PRIOR_SHA
    archive_z, idx = archive(dev)
    state = archive_z['anchor'][idx,1]
    fitted = stack([score(x) for x in state])
    true = archive_z['labels'][idx,1,0]
    changed = np.any(archive_z['labels'][idx,1,1:5]!=true[:,None],axis=1)
    near = abs(fitted['Z'])<=.30
    print('Development signed hits, Z 3A D+r A r D',len(idx),(true[:,None]==fitted['labels']).sum(0))
    print('Development native vs four twins, near and away',changed[near].sum(),near.sum(),changed[~near].sum(),(~near).sum())
    return check.main(dev,4)


def smoke(path):
    meta, r = dev(path)
    meta['stratum'] = np.zeros(4,int)
    pack.measure(r)
    measure = pack.diagnostic(meta,r,4)
    z = dict(**meta,coverage=measure,location=pack.location(meta,4))|r
    z['seed'] = meta['seed']
    rows = stack([follow.extend(z,i,True) for i in range(2)])
    native = tiny.train(tiny.initial(int(meta['seed'][0])),int(meta['seed'][0])+3100000,
                        steps=65536,release=RELEASE[:1])
    np.testing.assert_array_equal(native[follow.LATER,0],rows['more'][0,:,0])
    for key,name in [('end','quality'),('more','late_quality')]:
        w = rows[key][:,-1]
        rows[name] = np.array([[check.sectors(v)[1:] for v in sample] for sample in w])
    report.verify(z)
    with redirect_stdout(io.StringIO()) as f:
        report.tabulate(z,slice(None),ARMS,'dev')
        report.primary(z)
        report.variance(z)
        report.restoration(z,rows)
        report.repeat(z,dict(names=np.array(ARMS),**z))
    print('Development pipeline including stock through 65536 and report functions',len(f.getvalue().splitlines()),'lines')
    print('SHA256 of full dev suffix',digest(*r.values()))


def full(root):
    # All outputs here are private to this invocation. Committed evidence stays untouched.
    study.screen(root,9999)
    panel = study.panel(root)
    assert digest(*panel.values())==FORECAST_SHA
    study.suffix(root)
    study.suffix(root,'alt',N_ALT,[ARMS.index(k) for k in ALT_ARMS])
    follow.follow(root,N_LATE,N_LATER)
    positive.run(root,N_ALT)
    for name in ('main','alt','follow'):
        pack.package(root,root,name,ALT_ARMS)
    for name in ('evidence','alternate','restored','positive'):
        committed, new = np.load(HERE/(name+'.npz')), np.load(root/(name+'.npz'))
        assert committed.files==new.files
        for key in new.files:
            np.testing.assert_array_equal(new[key],committed[key])
        print('Bitwise reproduction of every array',name)
    report.report(root)


def main():
    p = argparse.ArgumentParser()
    stage = p.add_mutually_exclusive_group()
    stage.add_argument('--pilot',action='store_true')
    stage.add_argument('--replay',action='store_true')
    stage.add_argument('--full',action='store_true')
    p.add_argument('--work',type=Path)
    args = p.parse_args()
    if args.pilot or args.full:
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            path = args.work or Path(directory)
            path.mkdir(parents=True,exist_ok=True)
            if args.pilot:
                smoke(path)
            else:
                # Cheap common-state and native path check first.
                dev(path)
                full(path)
    else:
        report.report(HERE)
        if args.replay:
            replay.main(HERE)


if __name__=='__main__':
    main()
