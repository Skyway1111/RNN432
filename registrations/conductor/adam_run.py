from adam_field import *

def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def work(run):
    tic=process_time();wall=perf_counter()
    if run=='freeze':
        static=[grid(k,2**17) for k in (863520,863521)]
        design=list(panels(863600,12))
        def compute(s):
            w=payload(s)['state']
            return np.stack([forecast(w,g) for g in static]),dynamic(w,design)
    else:
        nets={s:initialize(s) for s in seeds}
        utility.calibrate(10)
        def compute(s):
            return np.stack([trial((s,nets[s]),64,s==seeds.start,repeat=r) for r in [False,True]])
    def save(s):
        path=dir0/f'{run}{s}.npz'
        if not path.exists():
            v=compute(s)
            if run=='freeze':
                np.savez(path.with_suffix('.tmp.npz'),fixed=v[0],dynamic=v[1])
            else:np.savez(path.with_suffix('.tmp.npz'),actual=v)
            os.replace(path.with_suffix('.tmp.npz'),path)
        return s
    with ThreadPoolExecutor(2) as pool:
        for s in pool.map(save,seeds):
            print(s,'cpu_s',round(process_time()-tic,3),'wall_s',round(perf_counter()-wall,3),flush=True)
    for k in (['fixed','dynamic'] if run=='freeze' else ['actual']):
        scores=np.stack([np.load(dir0/f'{run}{s}.npz')[k] for s in seeds])
        print(k,scores.shape,digest(scores))
if __name__=='__main__':
    assert sys.argv[1] in ('freeze','actual')
    work(sys.argv[1])
