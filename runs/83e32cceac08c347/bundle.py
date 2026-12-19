"""Store every terminal model and enough per-start measurements to reconstruct all bounds."""
from contextlib import contextmanager
from io import BytesIO
from tempfile import TemporaryDirectory
import study
from primary import *


def write_archive(folder,name,**values):
    file = folder/(name+'.npz')
    print(name,sha(values),end=' ')
    if file.exists():
        with np.load(file) as z:
            assert z.files==list(values)
            for k,v in values.items():
                np.testing.assert_array_equal(v,z[k])
        print('exact',file.stat().st_size)
    else:
        np.savez_compressed(file,**values)
        print('bytes',file.stat().st_size)


def read_archive(folder,name):
    with np.load(folder/(name+'.npz')) as z:
        return dict(z)


def name_fields(name,v,fields):
    return {name+'_'+k:v[k] for k in fields}


def subset(data,name):
    return {k[len(name)+1:]:v for k,v in data.items() if k.startswith(name+'_')}


def pack(dev,n,folder):
    folder.mkdir(exist_ok=True)
    def gather(key,k):
        return concat(dev,n,key,[k])[k]
    w = {a.lower():gather(a+'2','w')[:,:,-1].copy() for a in ('A','B')}
    write_archive(folder,'weights',**w)
    write_archive(folder,'start',cut=gather('cut','s')[:,:,0],mid=gather('A1','w')[:,:,-1])
    cut,mid,late,q,lead,d = load_scored(dev,n)
    repeat = concat(dev,n,'scoreB2',['spec','task','ang','raw','gate','freq'])
    dosage = np.load(WORK/('devdose.npz' if dev else 'dose.npz'))
    r = {}
    for src,name in ((cut,'cut'),(mid,'mid'),(late,'late')):
        r.update(name_fields(name,src,('spec','ang','task','freq','group')))
    r.update(name_fields('late',late,('raw','gate')))
    r.update(name_fields('repeat',repeat,('spec','task','ang','freq')))
    r.update(code=cut['code'],dose_log=cut['log'])
    write_archive(folder,'trajectory',**r)
    # Keep exactly the covariates read by the locked forecasts.
    land = concat(dev,n,'land',['a','b','bang'])
    geom = concat(dev,n,'geometry')
    covariates = dict(a=land['a'],b=land['b'],bang=land['bang'],
                      gram=geom['gram'][:,:,:3],role=geom['lead'][:,:,[0,4,5,8]])
    write_archive(folder,'predictors',**covariates)
    stat = {k:v for k,v in q.items() if k not in ('q','pred','spec')}
    write_archive(folder,'behavior',**stat,leaders=lead)
    x,y = late['spec'][:,:,-1],repeat['spec']
    qq = gather('causalB','spec')
    ct = np.concatenate([np.stack([x[:,:,0],x[:,:,3],q['spec']],2),
                         np.stack([y[:,:,0],y[:,:,3],qq],2)],1)
    extra = dict(checks=gather('proof','digest'),ct_spectra=ct,ct_quality=late['task'][:,:,-1,0],ct_agree=d[:,:,:2],
                 interaction=d,wheel=gather('wheel','wheel'),repeat_noise=gather('causalB','choice'))
    time = concat(dev,min(n,128),'time')
    extra.update(name_fields('time',time,('cut','a','b')))
    extra.update(name_fields('movement',dict(dosage),dosage.files))
    write_archive(folder,'evidence',**extra)
    dosage.close()


@contextmanager
def stage(dev,inputs,freq):
    # Reconstruct the scorer's ordinary file layout in a private directory.
    n = len(freq)
    with TemporaryDirectory(dir=WORK) as tmp:
        saved = study.WORK
        study.WORK = Path(tmp)
        try:
            for at in range(0,n,BLOCK):
                j = slice(at,at+BLOCK)
                np.savez(path(dev,at,'land'),**{k:inputs[k][j] for k in ['a','b','bang']})
                lead = np.zeros((BLOCK,len(KEYS),9,28))
                lead[:,:,[0,4,5,8]] = inputs['role'][j]
                np.savez(path(dev,at,'geometry'),lead=lead,gram=inputs['gram'][j])
                np.savez(path(dev,at,'scoreA1'),freq=freq[j])
            yield
        finally:
            study.WORK = saved


def verify_seal(name,values):
    # File hashes on the pinned machine, logged in the ledger before late continuation.
    expected = dict(frozen='199622ed505ada8c04712904ffef63af2be96da149570b9deb5694e1a7703e1f',
                    risk='ce8a6e1485c3c746339b019c2fdad086d2c20d69764b6c7d93ff1c92cd8f75dc')
    buffer = BytesIO()
    np.savez(buffer,**values)
    digest = sha256(buffer.getbuffer()).hexdigest()
    print('sealed archive',name,digest)
    assert expected[name]==digest


def restore(dev,n,folder,verify=False):
    raw,behavior,evidence,predictors = [read_archive(folder,k) for k in ('trajectory','behavior','evidence','predictors')]
    cut,mid,late = [subset(raw,k) for k in ('cut','mid','late')]
    assert len(cut['spec'])==n
    with stage(dev,predictors,mid['freq']):
        pred = freeze(dev,n)
        risk = forecast_risk(dev,n,pred)
    for key,vals in [('frozen',pred),('risk',risk)]:
        print('rebuilt',key,sha(vals))
        if not dev:
            verify_seal(key,vals)
        if verify:
            if dev:
                before = freeze(True,n)
                original = before if key=='frozen' else forecast_risk(True,n,before)
            else:
                original = read_archive(WORK,key)
            for k,v in vals.items():
                np.testing.assert_array_equal(original[k],v)
    return cut,mid,late,behavior,evidence,pred,risk


def recount(dev,n,folder,verify):
    cut,mid,late,q,z,pred,risk = restore(dev,n,folder,verify)
    lead = q['leaders']
    target = dict(wrong=late['freq'][:,:,-1],**roles(lead))
    out = Table()
    imprint(out,cut,mid,late,q,lead,z['interaction'])
    distribution(out,late,q,pred,target,risk)
    decisions(out,q)
    print('strict pointwise bounds',sum(int(v[-1]) for v in out.records),'of',len(out.records))


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('dev','pack','recount','compare')
    dev = mode=='dev'
    n,folder = (16,WORK/'mini') if dev else (N,HERE)
    if mode in ('dev','pack'):
        pack(dev,n,folder)
    if mode!='pack':
        recount(dev,n,folder,mode!='recount')
