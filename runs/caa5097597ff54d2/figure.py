"""Generate a self-contained view from the two numerical bundles."""
import json
import numpy as np

from probe import HERE, CACHE, TARGET
from report import W, SIMPLE, SIMPLE_H, MODELS, sustained

f = np.load(HERE/'sealed.npz')
o = np.load(HERE/'observed.npz')
names = f['names'].tolist()
g = o['obs'][:,:,0]
p,q = f['forecast'].transpose(3,0,1,2)


def reduction(loss, methods, controls):
    risks = W@loss.T
    ref = risks[:,[methods.index(k) for k in controls]].min(1)
    z = 100*(1-risks[:,methods.index('clock')]/ref)
    return np.round(np.r_[z[0],np.percentile(z[1:],[2.5,97.5])],3).tolist()


data = dict(
    g=(100*g).round(4).tolist(),
    clock=(100*p[names.index('clock')]).round(4).tolist(),
    basic=(100*p[names.index('basic')]).round(4).tolist(),
    threshold=100*TARGET,
    metrics=[reduction(((p-g[:,1:])**2).mean(2),names,SIMPLE),
             reduction(((q-sustained(g)[:,1:])**2).mean(2),names,SIMPLE),
             *(reduction(o['scores0'][:,:,:,j].sum(2),MODELS,SIMPLE_H) for j in (0,1))],
)
page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root { --obs:var(--foreground,#292a33); --pred:var(--chart-2,#087e81); --rival:var(--chart-4,#b87816); --mut:var(--muted-foreground,#73737f); --line:var(--border,#dedee7) }
body {margin:0;color:var(--obs);font:13px/1.4 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
header,.legend,.key {display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header {justify-content:space-between} strong {font-size:14px;font-weight:610}
.legend{gap:16px;margin:8px 0 2px} .key {gap:5px;font-size:12px}
i {display:inline-block;width:17px;height:0;border-top:2.4px solid currentColor}
select {color:inherit;background:var(--card,transparent);border:1px solid var(--line);border-radius:7px;font:inherit;padding:4px 7px}
svg {display:block;width:100%;overflow:visible} text {fill:var(--mut);font:11.5px var(--font-sans,system-ui)}
#trace {height:213px} #interval {height:158px} .dim,p {color:var(--mut);font-size:12px;margin:5px 0}
section {margin-top:15px;padding-top:12px;border-top:1px solid var(--line)}
b {font-weight:600; color:var(--obs)} #values {margin-top:3px}
</style>
<header><strong>Final pair contribution · accuracy points</strong><select id="pick" aria-label="Training starts sorted by absolute final forecast error" title="Largest absolute final errors first"></select></header>
<div class="legend"><span class="key"><i></i>Measured</span><span class="key"><i style="color:var(--pred);border-top-style:dashed"></i>Clock</span><span class="key"><i style="color:var(--rival);border-top-style:dotted"></i>Simple regression</span><span class="key"><i style="color:var(--mut);border-top-style:dashed;border-top-width:1px"></i>75% of perfect</span></div>
<svg id="trace" role="img" aria-label="Pair contribution by update"></svg>
<p id="values"></p>
<section><strong>Error reduction against the best simple forecast</strong>
<p>Positive values favor the clock. Bars span the paired 95% intervals across 96 learners.</p>
<svg id="interval" role="img" aria-label="Relative error reductions and bootstrap intervals"></svg>
<p>The two choice tests use inputs where the last value sets a record. The final row conditions on a wrong answer.</p></section>
<script>
const data=DATA, sel=document.querySelector('#pick'), view=document.querySelector('#trace'), plot=document.querySelector('#interval');
sel.add(new Option('All 96 learners',-1));
const ordered=data.g.map((row,i)=>[i,Math.abs(row[6]-data.clock[i][5])]).sort((a,b)=>b[1]-a[1]);
for(const [i] of ordered)sel.add(new Option('Start '+(2160096+i),i));
const text=(x,y,s,pos='start',c='var(--mut)')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+pos+'" style="fill:'+c+'">'+s+'</text>';
const line=(x,y,u,v,c='var(--line)',w=1,d='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+d+'"/>';
const mean=rows=>rows[0].map((_,j)=>rows.reduce((a,row)=>a+row[j],0)/rows.length);
const sign=x=>(x<0?'−':x>0?'+':'')+Math.abs(x).toFixed(2)+'%';
function draw(){
 const w=view.clientWidth, idx=+sel.value, all=idx<0, series=v=>all?mean(v):v[idx];
 const g=series(data.g), clock=[g[0],...series(data.clock)], basic=[g[0],...series(data.basic)];
 const X=j=>28+(w-50)*j/6,Y=y=>171-8.45*y;
 let s='';
 for(const v of [0,5,10,15])s+=line(28,Y(v),w-15,Y(v))+text(20,Y(v)+4,v,'end');
 s+=line(28,Y(data.threshold),w-22,Y(data.threshold),'var(--mut)',1,'3 5');
 for(let j=0;j<7;j++)s+=text(X(j),188,['16k','33k','66k','131k','262k','524k','1.05m'][j],'middle');
 s+=text(w/2,207,'Training updates · log scale','middle');
 const path=(r,c,sw,d='',o=1)=>'<polyline fill="none" stroke="'+c+'" stroke-width="'+sw+'" opacity="'+o+'" stroke-dasharray="'+d+'" points="'+r.map((v,j)=>X(j)+','+Y(v)).join(' ')+'"/>';
 if(all)for(const row of data.g)s+=path(row,'var(--mut)',.8,'',.115);
 s+=path(g,'var(--obs)',2.1)+path(basic,'var(--rival)',2.7,'2 3')+path(clock,'var(--pred)',2.5,'7 4');
 for(let j=0;j<7;j++)s+='<circle cx="'+X(j)+'" cy="'+Y(g[j])+'" r="2.9" fill="var(--obs)"/>';
 view.innerHTML=s;
 document.querySelector('#values').innerHTML=(all?'Mean at the final update':'At the final update')+' <b>'+g[6].toFixed(2)+'</b> measured, <b>'+clock[6].toFixed(2)+'</b> clock, <b>'+basic[6].toFixed(2)+'</b> simple.'+(all?' Faint lines show individual learners.':' Starts are ordered by absolute final error.');
 const left=w<450?117:145, right=w-62, x=value=>left+(right-left)*(value+25)/45;
 s='';
 for(const k of [-20,-10,0,10,20])s+=line(x(k),4,x(k),128,k?'var(--line)':'var(--mut)',k?1:1.3)+text(x(k),146,k+'%','middle');
 data.metrics.forEach(([m,lo,hi],j)=>{
   const y=17+31*j, col='var(--pred)';
   s+=text(0,y+4,['Gain','Timing','All choices','Wrong destination'][j],'start','var(--obs)');
   s+=line(x(lo),y,x(hi),y,col,2)+line(x(lo),y-4,x(lo),y+4,col,1.5)+line(x(hi),y-4,x(hi),y+4,col,1.5);
   s+='<circle cx="'+x(m)+'" cy="'+y+'" r="4" fill="'+col+'"><title>'+sign(lo)+' to '+sign(hi)+'</title></circle>';
   s+=text(w-2,y+4,sign(m),'end','var(--obs)');
 });
 plot.innerHTML=s;
}
sel.addEventListener('change',draw);
new ResizeObserver(draw).observe(view);draw();
</script></html>'''
CACHE.mkdir(exist_ok=True)
(CACHE/'clock.html').write_text(page.replace('DATA',json.dumps(data,separators=(',',':'))))
