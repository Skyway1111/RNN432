"""Hash predictions before opening the held futures. Score the same bytes after opening them."""
from hashlib import sha256
import sys
from time import process_time

import numpy as np

from probe import CACHE, HERE, TEST, archive
from destinations import HOLD_N, SEED_H, MODELS, dest_truth, draw, make, probabilities

REPEAT_SEED = 5113000
SEEDS = [SEED_H, REPEAT_SEED]
COLUMNS = ['all', 'wrong', 'moved', 'new', 'rank3', 'last', 'other']
SCORES = ['Brier', 'Bwrong', 'Bmoved', 'Bnew', 'hit', 'hitWrong', 'hitMoved', 'hitNew',
          'modeWrong', 'modeMoved', 'modeNew']


def score(p, conditional, y, warm):
    # Candidate indices are local to the input and correspond one-to-one to the ten real slots.
    wrong = y!=0
    moved = wrong & (y!=warm)
    new = wrong & (warm==0)
    match = p.argmax(-1)==y
    cmatch = (conditional.argmax(-1)+1)==y
    full = ((p-np.eye(10)[y])**2).sum(-1)
    risk = ((conditional-np.eye(10)[y][...,1:])**2).sum(-1)
    counts = [np.ones_like(y),wrong,moved,new,y==1,y==9,(y>1)&(y<9)]
    metrics = [full, risk*wrong, risk*moved, risk*new, match, cmatch*wrong, cmatch*moved,
               cmatch*new, match*wrong, match*moved, match*new]
    return np.stack([x.sum(1) for x in counts],-1), np.stack([x.sum(1) for x in metrics],-1)


def pair_scores(ids, ws, y, seed, n):
    # Same-rate challenge. Compare the nine weakest vs nine strongest unordered pairs.
    from probe import unpack
    context = np.load(CACHE/'start.npz')
    i, j = np.triu_indices(9, 1)
    rows = []
    for k,w,truth in zip(ids,ws,y):
        _, order = draw(k,n,seed)
        a,b = order[:,:2].T
        wi,_,wo = unpack(w)
        raw = np.linalg.norm((wo[i]-wo[j])*wi,axis=1)
        rank = [context[key][k-96,i,j] for key in ['dist','hit']] + [raw]
        metrics = []
        for v in rank:
            bins = v.argsort(kind='stable').argsort()//9
            table = np.zeros((9,9),int)
            table[i,j] = table[j,i] = bins
            for group in (0,3):
                mask = table[a,b]==group
                metrics.append(np.stack([(truth[:,mask]==r).mean(1) for r in (0,1,9)],1))
        rows.append(metrics)
    return np.asarray(rows)


def run(seed, phase, small=False):
    ids = TEST[:4] if small else TEST
    n = 1024 if small else HOLD_N
    inputs = archive(ids,[0])[:,0]
    model = dict(np.load(CACHE/'fits.npz'))
    hashes = {m:sha256() for m in MODELS}
    outputs, counts, pairs = [], [], []
    if phase=='grade':
        late = archive(ids, np.arange(1,7))
    for k in range(0,len(ids),4):
        sl = slice(k,k+4)
        block = ids[sl]
        data = make(block,inputs[sl],'start',n,seed)
        if phase=='grade':
            if seed == SEED_H:
                truth = dest_truth(block,late[sl],n,seed)
            else:
                from verify import torch_choices
                truth = torch_choices(block,late[sl],seed,n)
            pairs.append(pair_scores(block,inputs[sl],truth,seed,n))
        for t in range(6):
            scores = []
            for method in MODELS:
                p = probabilities(data,model,t,method)
                assert np.isfinite(p).all() and p.min()>=0 and abs(p.sum(-1)-1).max()<1e-12
                conditional = p[..., 1:]
                if method=='persist':
                    conditional = np.eye(9)[data['wrong']-1]
                    hashes[method].update(conditional.tobytes())
                else:
                    conditional = conditional/conditional.sum(-1,keepdims=True)
                assert np.isfinite(conditional).all()
                hashes[method].update(p.tobytes())
                if phase=='grade':
                    count, values = score(p,conditional,truth[:,t],data['warm'])
                    scores.append(values)
            if phase=='grade':
                outputs.append(np.stack(scores,0))
                counts.append(count)
        if (k+4)%32==0 or small:
            print(phase,seed,k+4,'starts CPU',round(process_time(),2))
    if phase=='grade':
        values = np.array(outputs).reshape(-1,6,len(MODELS),4,len(SCORES))
        values = values.transpose(2,0,3,1,4).reshape(len(MODELS),len(ids),6,len(SCORES))
        total = np.array(counts).reshape(-1,6,4,len(COLUMNS)).transpose(0,2,1,3).reshape(len(ids),6,len(COLUMNS))
        assert np.all(total[:,:,0]==n) and np.array_equal(total[:,:,1],total[:,:,4:].sum(-1))
        np.savez(CACHE/f'choices-{seed}.npz',scores=values,counts=total,pairs=np.concatenate(pairs),
                 methods=MODELS,columns=COLUMNS,metrics=SCORES)
    return np.array([h.hexdigest() for h in hashes.values()])


def check_or_save(name, data):
    path = HERE/f'{name}.npz'
    if path.exists():
        old = np.load(path)
        assert set(old.files)==set(data)
        for key,value in data.items():
            np.testing.assert_array_equal(old[key],value,err_msg=f'{path.name}/{key}')
        print('matched',path.name)
    else:
        np.savez_compressed(path,**data)
        print('saved',path.name)


if __name__=='__main__':
    stage = sys.argv[1]
    assert stage in ('smoke','seal','grade')
    if stage=='smoke':
        run(SEED_H, 'seal', True)
    elif stage=='seal':
        h = np.stack([run(seed,'seal') for seed in SEEDS])
        check_or_save('sealed',dict(**dict(np.load(CACHE/'clock.npz')),methods=MODELS,hashes=h,
                                   **dict(np.load(CACHE/'fits.npz'))))
        print('all choice SHA256 aggregate',sha256(h.tobytes()).hexdigest())
    else:
        idx = int(sys.argv[2])
        sealed = np.load(HERE/'sealed.npz')
        np.testing.assert_array_equal(sealed['methods'],MODELS)
        np.testing.assert_array_equal(sealed['hashes'][idx],run(SEEDS[idx],'grade'))
        print('all prediction hashes matched for', SEEDS[idx])
