"""Post hoc residual check at the one failed ten-bit rescue."""
from base import CUDA, HERE, CE, setup, memory, np, th, train
from check import stock_init
from mechanics import sensor, stock_adam

setup()
seed,t = 5557003,1048575
with np.load(HERE/'evidence.npz') as z:
    raw = th.as_tensor(z['rep_local_raw'].reshape(8,8,14,432)[-1,3],device=CUDA)
    inv = th.as_tensor(z['rep_inverted'][-1,3],device=CUDA)
w = raw[0]
x = train.stock_x(seed,t)
y = x.argsort(-1)[:,-2].contiguous()
net = stock_init(seed).to(CUDA)
sensor(net)
for p,src in zip(net.parameters(),w.split((16,256,160))):
    p.detach().copy_(src.view_as(p))
z = net(x)
d = th.autograd.grad(CE(z,y),z)[0]*1024
h = net.observed.contiguous()
src = (HERE/'.cache'/'grad.cu').read_text().replace('int measure)', '''int measure,
    const float *derivative, const float *stock_h, int force, const float *native_z, float *scores)''')
src = src.replace('float mx = i<10', """if(i<10) {
        scores[row*10+i]=z;
        if(force&4) z=native_z[row*10+i];
    }
    float mx = i<10""")
src = src.replace('float z = 0;',"""if(force&8) h[9]=stock_h[(row*10+9)*16+i];
    float z = 0;""")
src = src.replace('float u = 0,', '''if ((force&1) && i<10) dz=derivative[row*10+i];
    float u = 0,''')
src = src.replace('g[k] += u*unit(h[t-1],k);','''float a0 = unit(h[t-1],k);
                if (force&2) a0 = stock_h[(row*10+t-1)*16+k];
                g[k] += round10(u)*round10(a0);''')
src = '''__device__ __forceinline__ float round10(float x) {
    unsigned v=__float_as_uint(x);
    return __uint_as_float((v+4095u+((v>>13)&1u)) & 0xffffe000u);
}
''' + src
kernel = th.cuda._compile_kernel(src,'backward')
print('outlier',seed,t,'stock grad and v at coordinate 135',raw[3,135].item(),raw[7,135].item())
scores = th.empty_like(z).contiguous()
for mode in (0,1,2,3,4,8,17):
    use = other if mode==17 else d
    tmp = w.new_empty((1,64,27,16))
    kernel(grid=(64,1,1), block=(256,1,1),args=[x,w,y,tmp,w,0,use.contiguous(),h,mode,z.detach().contiguous(),scores])
    q = tmp.sum(1)[0]
    grad = th.cat([q[0],q[1:17].T.flatten(),q[17:].flatten()])
    v = stock_adam(raw[:3],grad,t)[2]
    if not mode:
        assert th.equal(grad,inv[0]) and th.equal(v,inv[1])
        gz = scores.detach().clone().requires_grad_(True)
        other = th.autograd.grad(CE(gz,y),gz)[0]*1024
        print('max grouped vs stock logit difference',(gz-z).abs().max().item())
    label = {0:'G10',1:'stock dlogits',2:'stock h in dR',3:'both',4:'stock logits with G softmax',
             8:'stock final h with G readout and softmax',17:'stock CE on G logits'}[mode]
    print(label,'g[135], Δv[135], max |Δv|',
          grad[135].item(),(v[135]-raw[7,135]).item(),(v-raw[7]).abs().max().item())
memory()
