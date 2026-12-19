from follow import *
D=ROOT/'follow-test'
D.mkdir(exist_ok=True)
KEYS=range(2304012,2304096)
def seal(st):
    h=sha256()
    for s in KEYS:
        h.update((D/f'{st}{s}.npz').read_bytes())
    return h.hexdigest()
def go(st,index=0,total=1):
    t=process_time()
    assert st in ('f','o')
    if st=='o':assert seal('f')==(D/'lock').read_text()
    for s in KEYS[index::total]:
        p=D/f'{st}{s}.npz'
        if p.exists():continue
        if st=='f':r=predict(s)
        else:
            z=load(s)
            obs=run(fork(z['state']),s)
            assert np.isfinite(obs).all()
            r=dict(site=z['site'],seed=s,obs=obs)
        q=p.with_suffix('.tmp.npz')
        np.savez_compressed(q,**r)
        q.replace(p)
        print('done',st,s,round(process_time()-t,2),flush=True)
    if st=='f':
        v=seal(st);(D/'lock').write_text(v);print(v)
if __name__=='__main__':go(sys.argv[1],*map(int,sys.argv[2:]))
