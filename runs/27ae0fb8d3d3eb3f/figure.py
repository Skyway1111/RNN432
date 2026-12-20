"""Standalone paired effects in percentage points, with pointwise start intervals."""
import json
from pack import *
from endpoints import resampling

def chartdata():
    data = read(HERE/'counts.npz')
    boot = resampling()
    result = {}
    for age in AGES:
        panels = []
        for r in (0,1):
            y = decode(data[prefix('main',age,r)],PRIMARY)
            vals = select(y,('Y','acc','H','I'))
            changes = (vals[:,:,1:4]-vals[:,:,:1])*100
            interval = np.quantile(boot@changes.reshape(COUNT,-1),[.025,.975],axis=0)
            panels.append(np.stack([changes.mean(0),*interval.reshape(2,*changes.shape[1:])],axis=-1).round(3).tolist())
        result[age] = panels
    return json.dumps(result,separators=(',',':'))

source = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Which readout updates keep helping?</title>
<style>
*{box-sizing:border-box}body{font:14px/1.45 var(--font-sans,system-ui);color:var(--foreground,#192537);margin:0}
header,.legend,footer{display:flex;gap:10px 16px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
select,button{font:inherit;color:inherit;background:var(--card,transparent);border:1px solid var(--border,#bbc7d0);border-radius:6px;padding:5px 7px;cursor:pointer}
select{max-width:100%}.legend{margin-top:12px}b{font-weight:620}small,footer{color:var(--muted-foreground,#687383);font-size:12px}
svg{display:block;height:235px;width:100%;overflow:visible;touch-action:pan-y}
svg text{font:11px var(--font-sans,system-ui);fill:var(--muted-foreground,#687383)}
.grid{stroke:var(--border,#cbd5df)}.axis{stroke:var(--muted-foreground,#758293)}.pick{stroke:var(--primary,#354782);stroke-dasharray:3 4}
#d1{color:var(--chart-1,#0f766e)}#d2{color:var(--chart-2,#bb4c23)}#d3{color:var(--chart-3,#7058be)}
table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;margin:2px 0 7px}
td,th{text-align:right;padding:5px 0;border-bottom:1px solid var(--border,#cbd5df)}td:first-child,th:first-child{text-align:left}
th{font-size:12px;font-weight:500;color:var(--muted-foreground,#687383)}
#point{width:calc(100% - 44px);height:18px;margin:0 12px 0 32px;cursor:pointer}
@media(max-width:450px){header{gap:6px}select{font-size:12px}.legend{gap:5px 10px;font-size:12px}td{font-size:12px}svg text{font-size:10px}}
</style><body>
<header><select id="metric" aria-label="Outcome"><option>All four answers right</option><option>Ordinary accuracy</option><option>Final input highest</option><option>Final input second</option></select>
<select id="age" aria-label="Age at edit"><option value="65536">65,536 updates</option><option value="16384">16,384 updates</option><option value="8192">8,192 updates</option></select>
<select id="rep" aria-label="Replication"><option>First run</option><option>Repeat</option></select></header>
<div class="legend"><b id="d1">● Increase D</b><b id="d2">■ Lower T</b><b id="d3">▲ Worst margin</b></div>
<small>Percentage points versus untreated training · 192 paired learners</small>
<svg id="plot" role="img" aria-label="Changes at sampled updates since intervention"></svg>
<input id="point" type="range" min="0" max="7" value="3" aria-label="Select checkpoint">
<table><thead><tr><th id="stamp"></th><th>Change</th><th>95% interval</th></tr></thead><tbody id="rows"></tbody></table>
<footer>Checkpoints are evenly spaced. Constraints end after 512 updates. Intervals are pointwise across starts.</footer>
<script>
const data=DATA, ticks=[0,8,32,128,512,640,1024,2560], names=['Increase D','Lower T','Worst margin'];
const el=id=>document.getElementById(id),plot=el('plot'), colors=[1,2,3].map(k=>getComputedStyle(el('d'+k)).color);
const signed=v=>(v>0?'+':'')+v.toFixed(2).replace('-','−');
function draw(){
 const w=plot.clientWidth,L=40,R=w-20,H=197,T=16, dx=(R-L)/7, x=k=>L+dx*k;
 const ix=el('metric').selectedIndex, values=data[el('age').value][el('rep').selectedIndex].map(t=>t.map(a=>a[ix]));
 const f=values.flat().map(row=>row[0]), lo=Math.min(0,...f), hi=Math.max(0,...f);
 const step=[.05,.1,.2,.25,.5,1,2,3,4,5,10,20].find(t=>(hi-lo)/t<=5);
 const floor=Math.floor(lo/step)*step,ceil=Math.ceil(hi/step)*step, y=v=>H-(H-T)*(v-floor)/(ceil-floor);
 const k=+el('point').value;
 let svg='';
 for(let i=floor;i<ceil+step/2;i+=step){
  svg+='<path class="'+(Math.abs(i)<1e-7?'axis':'grid')+'" d="M'+L+' '+y(i)+'H'+R+'"/><text x="'+(L-7)+'" y="'+(y(i)+4)+'" text-anchor="end">'+Number(i.toFixed(2))+'</text>'}
 ticks.forEach((v,i)=>svg+='<text x="'+x(i)+'" y="218" text-anchor="middle">'+v+'</text>');
 svg+='<path class="pick" d="M'+x(k)+' 7V203"/>';
 for(let a=0;a<3;a++){
  const pts=values.map((row,i)=>[x(i),y(row[a][0])]);
  svg+='<polyline points="'+pts.join(' ')+'" stroke="'+colors[a]+'" fill="none" stroke-width="2.4" stroke-linejoin="round"/>';
  pts.forEach(([xp,yp],i)=>{
   const r=(i===k?5:3.2);
   const shape=a===0?'<circle r="'+r+'"/>':a===1?'<rect x="'+(-r)+'" y="'+(-r)+'" width="'+2*r+'" height="'+2*r+'"/>':'<path d="M0 '+(-r*1.25)+'L'+r*1.2+' '+r+'H'+(-r*1.2)+'Z"/>';
   svg+='<g transform="translate('+xp+' '+yp+')" fill="'+colors[a]+'">'+shape+'</g>';
  })
 }
 plot.innerHTML=svg;
 el('stamp').textContent=k?'After '+ticks[k]+' steps':'At the edit';
 el('rows').innerHTML=values[k].map(([v,l,h],a)=>'<tr><td style="color:'+colors[a]+'">'+names[a]+'</td><td><b>'+signed(v)+'</b></td><td>'+signed(l)+' to '+signed(h)+'</td></tr>').join('');
}
plot.onpointerdown=e=>{el('point').value=Math.round((e.clientX-plot.getBoundingClientRect().left-40)*7/(plot.clientWidth-60));draw()};
['point','metric','age','rep'].forEach(id=>el(id).oninput=draw);new ResizeObserver(draw).observe(plot);draw();
</script></body></html>'''
output = source.replace('DATA',chartdata())
path = HERE/'figure.html'
if path.exists():
    assert output==path.read_text()
else:
    path.write_text(output)
