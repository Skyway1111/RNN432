"""Recompute one complete 8-start block from packed weights, in an empty cache."""
import design as source
import study
import wheel
import mistakes
import causal
import leaders
from bundle import *


def independent_forecast(inputs,pred):
    with np.load(HERE/'ref.npz') as z:
        x,y = z['b'][:,[5,3]],z['t'][:,[0,1,3,4]]
    mu,b = x.mean(0),y.mean(0)
    a = (x-mu).swapaxes(1,2).reshape(-1,2)
    v = (y-b).swapaxes(1,2).reshape(-1,4)
    reg = .005*len(a)*np.diag(x.std((0,2))**2)
    beta = np.linalg.solve(a.T@a+reg,a.T@v)
    raw = inputs['b'][:,:,[5,3]]
    ans = np.maximum(b+np.einsum('...ij,ik->...kj',raw-mu,beta),0.)
    ans /= ans.sum(-1,keepdims=True)
    print('two-feature forecast maximum discrepancy',abs(ans-pred['winner']).max())
    np.testing.assert_allclose(ans,pred['winner'],rtol=0,atol=1e-12)


def packed(dev):
    n,folder,i = (16,WORK/'mini',0) if dev else (N,HERE,192)
    u = slice(i,i+BLOCK)
    cut,mid,late,q,e,pred,risk = restore(dev,n,folder)
    trajectory = read_archive(folder,'trajectory')
    start,final,inputs = (read_archive(folder,k) for k in ('start','weights','predictors'))
    repeat = subset(trajectory,'repeat')
    independent_forecast(inputs,pred)
    code = np.stack([codes(seeds(dev,at)) for at in range(n)])
    np.testing.assert_array_equal(trajectory['code'],code)
    print('paired assignments exact',len(code))
    x = evaluation(dev)
    a = final['a'][u]
    b = final['b'][u]
    c = collect(start['cut'][u],x,code[u],K0)
    m = collect(start['mid'][u],x,code[u],KEYS)
    v = collect(a,x,code[u],KEYS,True)
    w = collect(b,x,code[u],KEYB,True)
    for test,reference in ((c,cut),(m,mid),(v,late),(w,repeat)):
        for k in ('spec','ang','freq','task'):
            ref = reference[k][u]
            np.testing.assert_array_equal(test[k],ref if test is w else ref[:,:,-1])
    v['spec'] = v['spec'][:,:,None]
    np.testing.assert_array_equal(dmetrics(v,w,x[2]),e['interaction'][u])
    stim = stimulus(1899971 if dev else CALIBRATION)
    h,ang,operator = compute(start['mid'][u],stim,True)
    np.testing.assert_array_equal(h,inputs['b'][u])
    np.testing.assert_array_equal(ang,inputs['bang'][u])
    print('exact cut, 8192, A and B summaries, all D, early spectra and angles')
    with TemporaryDirectory(dir=WORK) as tmp:
        source.WORK = study.WORK = Path(tmp)
        try:
            for label,arr in [('A1',start['mid'][u]),('A2',a),('B2',b)]:
                np.savez(path(dev,i,label),w=arr[:,:,None])
            np.savez(path(dev,i,'land'),q=operator)
            prepare_risk(dev,i,i+8)
            geom = arrays(dev,i,'geometry')
            np.testing.assert_array_equal(geom['gram'][:,:,:3],inputs['gram'][u])
            np.testing.assert_array_equal(geom['lead'][:,:,[0,4,5,8]],inputs['role'][u])
            leaders.measure(dev,i,i+8)
            np.testing.assert_array_equal(arrays(dev,i,'leaders')['score'],q['leaders'][u])
            for branch in 'AB':
                causal.measure(dev,i,i+8,branch)
            wheel.inspect(dev,i,i+8)
            np.testing.assert_array_equal(arrays(dev,i,'wheel')['wheel'],e['wheel'][u])
            result = arrays(dev,i,'causal')
            for k,arr in q.items():
                if k!='leaders':
                    np.testing.assert_array_equal(result[k],arr[u])
            r = arrays(dev,i,'causalB')
            np.testing.assert_array_equal(r['spec'],e['ct_spectra'][u,len(KEYS):,2])
            np.testing.assert_array_equal(r['choice'],e['repeat_noise'][u])
            if not dev:
                g = np.pad(inputs['gram'],((0,0),(0,0),(0,0),(0,1)))
                words = np.concatenate([code[:,k,:4] for k in (0,0,1,0,0)],1)
                ctx = pred['winner'][:,:,2]@PHASES,g,mid['task'][:,:,-1,0],words
                assert sha256((HERE/'mistakes.npz').read_bytes()).hexdigest()=='a239833114e837bd3b163b70e3ff6acdd444a3ca4f57af2513185aa41401ba08'
                raw,assign = mistakes.block(False,i,ctx,n,read_archive(HERE,'mistakes'))
                lo = i-mistakes.START
                with np.load(HERE/'errors.npz') as ref:
                    for k,z in (('raw',raw),('assign',assign)):
                        np.testing.assert_array_equal(z,ref[k][lo:lo+8])
                print('exact error challenge, scores and conditional log losses')
        finally:
            source.WORK = study.WORK = WORK
    print('exact pair geometry, leaders, causal choices, operator forecasts, effects and wheels',i,i+BLOCK)


if __name__=='__main__':
    assert sys.argv[1] in ('dev','held')
    packed(sys.argv[1]=='dev')
