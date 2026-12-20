"""Acquire cases and publish the actual positive and negative proofs, without solver logs."""
from hashlib import sha256
from io import BytesIO
from resource import getrusage,RUSAGE_SELF
from time import monotonic, process_time
import argparse

import numpy as np

from data import HERE, ROOT, Network, calibration, draw, models, rng, tiny
from exact import Case, at_precision, static_coeffs
from solve import METHODS, Query

SPECS = {
    'main': ((0,1,'W/8'),(0,8,'W'),(0,32,'W4'),(0,0,'W_RMS'),(1,8,'M'),(2,8,'F')),
    'repeat': ((0,1,'W/8'),(0,8,'W'),(2,8,'F')),
    'tiny': ((0,8,'2048'),(1,8,'8192'),(2,8,'32768')),
}
SPECS['pilot'] = SPECS['main']
STATS = 'before pair D T K unlimited Tfixed scorefree maxD shared learned sham'.split()
DETAIL = 'margin D0 T0 K0 free0 scale cert actualD actualT editedgap rmsdose active'.split()
LOG = 'sign method nodes failures branches leaves support'.split()


def save(path, **arrays):
    if path.exists():
        with np.load(path) as src:
            assert set(src.files) == set(arrays)
            for k,v in arrays.items():
                np.testing.assert_array_equal(v,src[k],err_msg=k)
        action = 'identical replay'
    else:
        tmp = path.with_suffix('.partial.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.rename(path)
        action = 'saved'
    print(action,path.name,'bytes',path.stat().st_size,'sha256',sha256(path.read_bytes()).hexdigest())


def study(mode):
    if mode == 'tiny':
        return (*tiny(),4,6000)
    return (*models(mode=='pilot'),16,{'main':0,'repeat':4000,'pilot':8000}[mode])


def proof_metrics(query, proof, net, z, labels, rms):
    direct = np.zeros(z.shape[-1])
    if proof[0] == 1:
        direct += np.frombuffer(proof,dtype='<f8',offset=1)*query.rad
    logits = net.live(z,direct)
    ids = np.arange(4)
    y = logits[ids,labels]
    m = y-logits[ids,labels[[1,0,3,2]]]
    logits[:,labels[:2]] = -np.inf
    outer = y-logits.max(1)
    gap = min(m.min(),outer.min())
    D = m.mean()
    T = D-min(m.min(),2*outer.min())
    cost = np.sqrt(np.mean((direct/rms)**2))
    return D,T,gap,cost,int(np.count_nonzero(direct))


def measure(case,net,z,delta,selector,cal,cap,fp,check,labels):
    radius0,learned,sham,rms = cal
    radius = case.radius(selector or radius0)
    rad = selector*delta/8 if selector else radius0
    baseline = min(case.base)/case.den
    capped,free,mind,dshift = case.score(radius)
    shared = 0. if baseline > 0 else case.shared(radius)
    if selector == 0:
        live = min(case.margins(at_precision(learned,case.E))) > 0
        alt = min(case.margins(at_precision(sham,case.E))) > 0
    else:
        live = alt = False
    stat = [baseline > 0,min(case.base[j] for j in case.pair)>0,case.d4>0,case.t4>0,
            capped>0,free>0,capped>case.t4,free>case.t4,mind>0,shared is not None,live,alt]
    scale = max(np.sqrt(net.live(z).var(axis=-1).mean()),1.e-100)
    query = Query(case,net,z,rad,radius,cap)
    if check is None:
        proof = query.query(shared,dshift if mind > 0 else None)
        fp.write(proof)
    else:
        start = check.tell()
        result = case.check(radius,check)
        proof = check.getvalue()[start:check.tell()]
    if check is None:
        buf = BytesIO(proof)
        result = case.check(radius,buf)
        assert not buf.read()
    sign,value,leaves = result
    if sign == 1:
        change = proof_metrics(query,proof,net,z,labels,rms)
        assert change[2] > 0 and abs(change[2]-value) < 1.e-9*max(1.,scale)
    else:
        change = (0.,)*5
    assert sign == 1 or not (baseline > 0 or shared is not None or mind > 0 or live)
    diagnostic = [baseline,case.d4/(4*case.den),case.t4/(4*case.den),capped/(4*case.den),
                  free/(4*case.den),scale,value,*change]
    logs = [sign,query.method,query.nodes,query.fail,query.branch,leaves,query.cutsize]
    return stat,diagnostic,logs


def one(mode,i,ww,d,offset,n,cap,check=None):
    specs = SPECS[mode]
    shape = (n,len(specs))
    stats = np.zeros((*shape,len(STATS)),bool)
    details = np.zeros((*shape,len(DETAIL)))
    counts = np.zeros((*shape,len(LOG)),np.int32)
    nets = [Network(w,d) for w in ww]
    q = draw(ROOT+offset+i,n,len(nets[0].O))
    p,x,labels,diag = q
    fp = BytesIO()
    if mode in ('main','pilot'):
        radius,bias,fit = calibration(nets[0],i,mode=='pilot')
        # Sign-reversed bias has identical dose and obeys the same box.
        rms = np.where(radius>0,radius/.05,1.)
    else:
        radius = bias = np.zeros(d)
        fit = np.zeros(7)
        rms = np.ones(d)
    for age,net in enumerate(nets):
        selected = [(j,s) for j,(a,s,_) in enumerate(specs) if a == age]
        if not selected:
            continue
        coeff = static_coeffs(ww[age],d)
        z,delta = net.prepare(q)
        if age or mode in ('repeat','tiny'):
            root = {'pilot':8120, 'tiny':6500}.get(mode,1000)
            samples = rng(ROOT+root+i).normal(size=(2048,len(net.O)))
            rms = np.sqrt((net.drive(samples[:,:-1])**2).mean(0))
            rms = np.where(rms>0,rms,1.)
        cal = (radius,bias,-bias,rms)
        gaps = net.margins(z,labels)[0]
        for k in range(n):
            case = Case(coeff,p[k,0],x[k],labels[k])
            true = min(case.base)/case.den
            assert abs(gaps[k]-true) < 1.e-9*max(1.,abs(true))
            for j,s in selected:
                item = measure(case,net,z[k],delta[k],s,cal,cap,fp,check,labels[k])
                stats[k,j],details[k,j],counts[k,j] = item
    if check is not None:
        assert not check.read()
    return dict(stats=stats,details=details,counts=counts,diag=diag,fit=fit,bias=bias,box=radius),fp.getvalue()


def run(mode,lo,hi,n,cap,verify,path):
    start,clock = process_time(),monotonic()
    seeds,weights,d,offset = study(mode)
    stop = min(len(seeds),hi)
    specs = SPECS[mode]
    print('run',mode,'keys',ROOT+offset+lo,ROOT+offset+stop-1,'N',n,'nodes',cap,
          'models',seeds[lo],seeds[stop-1],'spec',specs,'verify',verify,flush=True)
    ref = np.load(path) if verify else None
    if verify:
        cuts,proofs = ref['cuts'],ref['proofs']
        original = {k:ref[k] for k in ('stats','details','counts','diag','fit','bias','box')}
    blocks, stream, sizes = [], [], [0]
    for idx,i in enumerate(range(lo,stop)):
        reader = BytesIO(proofs[cuts[idx]:cuts[idx+1]].tobytes()) if verify else None
        out,raw = one(mode,i,weights[i],d,offset,n,cap,reader)
        if verify:
            for name,v in out.items():
                src = original[name][idx]
                if name == 'counts':
                    v, src = v[:,:,[0,5]],src[:,:,[0,5]]
                np.testing.assert_array_equal(v,src,err_msg=str((name,i)))
        blocks.append(out)
        stream.append(raw)
        sizes.append(len(raw))
        if idx%16==15 or i == stop-1:
            print('through',i,'CPU',round(process_time()-start,2),'elapsed',round(monotonic()-clock,2),flush=True)
    a = {k:np.stack([b[k] for b in blocks]) for k in blocks[0]}
    counts = original['counts'] if verify else a['counts']
    print('feasible',np.round((counts[...,0]>0).mean((0,1)),5),
          'unknown',(counts[...,0]==0).sum((0,1)))
    print('stored method totals' if verify else 'method totals',np.bincount(counts[...,1].ravel(),minlength=len(METHODS)),
          'nodes,solver failures,branches,proof leaves',counts[...,2:6].sum((0,1,2)))
    if verify:
        ref.close()
        print('all dyadic proofs, negative partitions, controls and replayed logits verified')
    else:
        raw = np.frombuffer(b''.join(stream),np.uint8)
        save(path,**a,seeds=seeds[lo:stop],proofs=raw,cuts=np.cumsum(sizes),
             specs=np.array([x[2] for x in specs]),n=n,cap=cap)
    print('CPU %.3f elapsed %.3f peak %d KiB' % (process_time()-start,monotonic()-clock,
                                                        getrusage(RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('mode',choices=SPECS)
    arg.add_argument('--lo',type=int,default=0)
    arg.add_argument('--hi',type=int,default=304)
    arg.add_argument('--n',type=int,default=64)
    arg.add_argument('--cap',type=int,default=255)
    arg.add_argument('--verify',action='store_true')
    arg.add_argument('--name')
    args = arg.parse_args()
    out = HERE/((args.name or args.mode)+'.npz')
    out.parent.mkdir(exist_ok=True)
    run(args.mode,args.lo,args.hi,args.n,args.cap,args.verify,out)
