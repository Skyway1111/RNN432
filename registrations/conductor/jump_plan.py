from jump_local import *
def cut(s,z):
    return old(s,z) if s<starts.start else np.load(target(s,z))['state']
def prediction(job):
    s,z,_=job;d,n=z
    path=target(s,z,'prior')
    if not path.exists():
        q=cut(s,z)
        a=areas(q,z,s,k={16:12,4:14,2:14}[d])
        w,b,e=start(q,z,s)
        save(path,**a,a=w,b=b,signs=np.sign(q[0,:d]))
    return s,z
def mc(job):
    s,z,_=job
    path=target(s,z,'local')
    if not path.exists():
        q=cut(s,z);a=law(s,z,q,orders=(17,19))
        if z[0]==2:
            w,b,_=start(q,z,s)
            v=integrate2(field.unpack(w[0],*z),field.unpack(b[0,0],*z),response.scale(q[2],AGE),96,128)
            check=np.max(np.abs(v-a[0]))
        else:check=0.
        save(path,local=a,check=np.asarray(check))
    return s,z
def suffix(job):
    s,z,_=job
    path=target(s,z,'suffix')
    if not path.exists():
        q=cut(s,z);area=dict(np.load(target(s,z,'prior')))
        a=np.stack([multiple(q,z,s,area,alpha=i) for i in range(len(doses))])
        np.testing.assert_array_equal(a[:,0,0],np.broadcast_to(area['a'][0],(len(doses),len(q[0]))))
        np.testing.assert_array_equal(a[:,0,1:],np.broadcast_to(area['b'][:,0,None],a[:,0,1:].shape))
        np.testing.assert_array_equal(a[:,:,0],np.broadcast_to(a[0,:,0],a[:,:,0].shape))
        save(path,a=a)
    return s,z
def replica(job):
    s,z,_=job
    path=target(s,z,'replica')
    if not path.exists():
        q=cut(s,z);area=dict(np.load(target(s,z,'prior')))
        a=np.stack([multiple(q,z,s,area,alpha=i,r=1) for i in (0,2)])
        save(path,a=a)
    return s,z
if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode=='check':
            g=range(865010,865011)
            for tag,fn in [('prior',prediction),('local',mc),('suffix',suffix),('replica',replica)]:
                launch(g,fn,tag)
        else:
            fn={'prior':prediction,'local':mc,'suffix':suffix,'replica':replica}[mode]
            launch(starts,fn,mode)
