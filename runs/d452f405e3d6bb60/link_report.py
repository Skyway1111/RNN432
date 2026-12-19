"""Prospective evaluation of the natural-event supplement and exploratory diagnosis of transfer."""
from link import *
from report import curve


def first_step(x,e,f,q):
    from audit import grad
    errors=[]
    for i,seed in enumerate(x['seed']):
        stream=rng(seed,1)
        stream.bit_generator.state=json.loads(str(e['rng'][i]))
        xy=stream.standard_normal((2,BATCH))
        t=int(e['t'][i]);j=int(x['j'][i])
        w=q['initial'][i]
        _,m,v=e['state'][i]
        g,r=grad(w,xy,j,np.zeros(len(w)))
        g[f['hold'][i]>0,j]=r['zero'][f['hold'][i]>0]
        g[TREAT.index('back'),j]*=-1
        lr=next_step(t)
        post=w-lr*(.001*w+(.9*m+.1*g)/(np.sqrt((.999*v+.001*g*g)/(1-.999**(t+1)))+1e-8))
        errors.append(abs(post-q['land'][i,0]).max())
    print('autograd W max error on all first steps',max(errors))
    assert max(errors)<2e-12


def evaluate_link():
    x,e,f=sets_at(HERE)
    print('P7 link signs and controls, bare first reversal')
    print('seeds',f['seed'])
    ix=TREAT.index
    z=np.stack([canonical(s,j,p)[0] for s,j,p in zip(e['state'],x['j'],x['p'])])
    for name,col in zip(['A','C','L','J','D','B','K','E'],z.T):quant(name,col)
    quant('time',e['t']);quant('h*',f['h'])
    print('5D predicted Y counts flip,flipOnly,early,late',f['win'].sum(0))
    kernel_polar()
    fp=forecasts(x,e)
    for k in f:np.testing.assert_array_equal(f[k],fp[k])
    print('P7 forecast replay',digest(*f.values()))
    drift=np.array([forecast(row(x,i),flipped(row(x,i),row(e,i)),'drift') for i in range(len(f['seed']))])
    for stage in [1,8]:
        path=HERE/f'link_out{stage}.npz'
        if not path.exists():continue
        q=load(path)
        np.testing.assert_array_equal(x['seed'],q['seed'])
        print('Stage',stage,'hash',digest(*q.values()))
        if stage==1:
            first_step(x,e,f,q)
            for i in range(2):
                seed=int(x['seed'][i])
                q0=prefix((seed,tiny.initial(seed),0,0))
                event0=variant('ordinaryN',q0)
                for k in e:np.testing.assert_array_equal(e[k][i],event0[k])
            print('two full native prefixes and first events exact')
            repeat_inputs=[{k:v[:2] for k,v in d.items()} for d in [x,e,f]]
            repeat=run_trials(*repeat_inputs,stage)
            for k in q:np.testing.assert_array_equal(q[k][:2],repeat[k])
            print('two warmup replays bitwise exact')
            w=q['initial']
            np.testing.assert_array_equal(w[:,ix('native')],e['state'][:,0])
            np.testing.assert_array_equal(w[:,ix('native')],w[:,ix('back')])
            dose=np.linalg.norm(w-w[:,:1],axis=-1)
            for arm_name in ['away','input','self','flip','flipOnly']:
                np.testing.assert_allclose(dose[:,ix(arm_name)],-2*z[:,1],rtol=1e-9,atol=1e-14)
            print('same-dose checks pass')
            initial=point(w)
            summary('link at onset',TREAT,initial,x)
            delta=np.array([compare(geometry(v[ix('flip')])[0],geometry(v[0])[0])[0] for v in w])
            stat('P7 onset argmax disagreement',delta,.001,-1)
            print('onset disagreement, mean and maximum',float(delta.mean()),float(delta.max()))
            pairs('link at onset',w,TREAT,[('flip','native'),('self','native'),('input','native')])
        pos=point(q['land'])
        curve('link stage '+str(stage),[1,16,32,64,128,256,512],TREAT,pos,TREAT)
        print('recross within first 64',(q['recross']<=64).sum(0))
        quant('actual back sign changes',q['turns'])
        tau=q['tau'][:,ix('flip')]
        stat('P7 |growth error| flip',abs(f['tau']-tau),8.,-1)
        group('growth and drift',{'actual':tau,'2D':f['tau'],'drift':drift,'drift MAE':abs(drift-tau)})
        print('large errors seed/predicted/actual',np.column_stack([x['seed'],f['tau'],tau])[abs(f['tau']-tau)>=8])
        for time,w in [('post512',q['land'][:,-1]),('warm',q['warm'])]:
            s=point(w)
            summary('link '+time,TREAT,s,x)
            pairs('link '+time,w,TREAT,[('flip','mask'),('flip','native'),('flip','input'),('back','mask'),
                  ('flip','back'),('flip','zero'),('late','early'),('cycleLate','cycleEarly')],[('flip','mask')])
            y=lambda k:(s[:,ix(k),0]==0).astype(float)
            gap=y('late')-y('early')
            cycle=y('cycleLate')-y('cycleEarly')
            stat('P7 bilateral flip '+time,y('flip'),.8 if time=='post512' else .85)
            stat('P7 back '+time,y('back'),.6 if time=='post512' else .65)
            stat('P7 h*+12 minus h*−12 '+time,gap,.55 if time=='post512' else .25)
            group('cycle and rivals '+time,{'cycle':cycle,'h* less cycled':gap-cycle,'flip minus zero':y('flip')-y('zero'),
                  'flip minus back':y('flip')-y('back'),'flip minus input':y('flip')-y('input')})
            if time=='post512':
                stat('P7 zero',y('zero'),.60)
                for key in ['native','mask','flipOnly','away','self']:
                    stat('P7 flip minus '+key,y('flip')-y(key),.6,lower=0)
                stat('P7 flip minus input',y('flip')-y('input'),.15)
                stat('P7 flip accuracy minus mask',s[:,ix('flip'),2]-s[:,ix('mask'),2],.16)
            else:stat('P7 flip minus mask warm',y('flip')-y('mask'),.35)
            for key in ['flip','back','zero','input','early','late']:
                print(key,'negative cases',f['seed'][y(key)==0])
            stat('5D hits on flip,flipOnly,early,late',(f['win']==np.stack([y(k) for k in ['flip','flipOnly','early','late']],axis=1)).mean(1))
            print('accuracy errors vs 5D',abs(point(f['w'])[:,:,2]-s[:,[ix(k) for k in ['flip','flipOnly','early','late']],2]).mean(0))


if __name__=='__main__':evaluate_link()
