"""Inline chart for aggregate response and learner-level threshold transfer."""
import json
import numpy as np
from metrics import Stats, curve, h, crossings
from common import HOME, load

def dataset(name):
    p,d = [load(HOME/f'{s}_{name}.npz') for s in ('prior','live')]
    s = Stats(len(p['ids']))
    out = []
    for k in (0,1):
        a,b = curve(p,k),curve(d,k)
        band = np.quantile(s.B[1:]@b,[.025,.975],axis=0)
        lines = np.vstack([a.mean(0),b.mean(0),band])
        nx = np.stack(crossings(a)).astype(int) @ np.stack(crossings(b)).T
        out.append(dict(lines=(100*lines).round(6).tolist(),classes=nx.tolist(),
                        extent=[round(float(h(v.mean(0))),3) for v in (a,b)],
                        individual=np.column_stack([h(a),h(b)]).round(4).tolist()))
    return out

print('''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<style>
*{box-sizing:border-box}body{margin:0;font:13px/1.45 var(--font-sans,sans-serif);color:var(--foreground)}
.controls,.legend{display:flex;align-items:center;gap:7px 16px;flex-wrap:wrap}.controls{justify-content:space-between}
select{border:1px solid var(--border);border-radius:6px;font:inherit;color:inherit;background:var(--card);padding:5px}
.plots{display:grid;grid-template-columns:1.45fr 1fr;gap:18px}section{min-width:0}
h3{font-size:14px;margin:14px 0 3px}.sub{color:var(--muted-foreground);font-size:12px}
svg{display:block;width:100%;height:217px;overflow:visible}svg text{font:11px var(--font-sans,sans-serif);fill:var(--muted-foreground)}
.legend{font-size:12px;margin-top:9px}.sample{width:18px;border-top:2px solid var(--chart-1);display:inline-block;vertical-align:middle;margin-right:5px}
.dash{border-top:2px dashed var(--chart-3)}#notes{font-size:12px;margin-top:10px}
@media(max-width:570px){.plots{grid-template-columns:1fr;gap:6px}svg{height:195px}}
</style></head><body>
<div class="controls"><select aria-label="Measure" id="measure"><option>Pair revision G</option><option>Ordinary accuracy A</option></select>
<label>Training step <select id="age"><option>32,768</option><option>16,384</option></select></label></div>
<div class="legend"><span><i class="sample"></i>Observed</span><span><i class="sample dash"></i>Forecast</span><span class="sub">Bars show paired 95% intervals</span></div>
<div class="plots"><section><h3>Mean gain after two updates</h3><div class="sub">Positive arm − negative arm, percentage points</div>
<svg id="dose" role="img" aria-label="Gain against carried recurrent momentum"></svg></section>
<section><h3>Positive share of the dose range</h3><div class="sub">One point per learner, diagonal is exact</div>
<svg id="scatter" role="img" aria-label="Positive share observed versus forecast per learner"></svg></section></div>
<div id="notes"></div>
<script>const rows='''+json.dumps([dataset('main'),dataset('earlier')],separators=(',',':'))+''';
const el=id=>document.getElementById(id), a='var(--chart-1)',p='var(--chart-3)',grid='var(--border)',fg='var(--muted-foreground)';
function draw(){
 const d=rows[el('age').selectedIndex][el('measure').selectedIndex], raw=d.lines.flat(), lower=Math.min(...raw,0),upper=Math.max(...raw,0);
 const step=Math.ceil((upper-lower)*100/4)/100;
 const lo=Math.floor(lower/step)*step,hi=Math.ceil(upper/step)*step;
 const l=(x,y,u,v,c,w=1,extra='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'" '+extra+'/>';
 const text=(x,y,msg,anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+msg+'</text>';
 const point=(x,y,r,c,op=1)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" opacity="'+op+'"/>';
 for(const plot of ['dose','scatter']){
  let svg=el(plot),w=svg.clientWidth,b=svg.clientHeight-41,t=13,left=plot==='dose'?43:39,right=w-14;
  let x=v=>left+(right-left)*v,y=v=>b-(b-t)*(plot==='dose'?(v-lo)/(hi-lo):v),s='';
  for(let j=0;j<=4;j++){let v=j/4;s+=l(x(v),b,x(v),t,grid)+text(x(v),b+16,(100*v)+'%')}
  if(plot==='dose'){
   for(let j=0;j<=Math.round((hi-lo)/step);j++){
    let v=lo+j*step;s+=l(left,y(v),right,y(v),Math.abs(v)<1e-8?fg:grid)+text(left-7,y(v)+4,(Math.abs(v)<1e-8?0:v).toFixed(2),'end')
   }
   for(let j=0;j<=4;j++){
    let u=x(j/4),h=y(d.lines[2][j]),k=y(d.lines[3][j]);
    s+=l(u,h,u,k,a)+l(u-3,h,u+3,h,a)+l(u-3,k,u+3,k,a);
    if(j) for(let i=0;i<2;i++)s+=l(x((j-1)/4),y(d.lines[i][j-1]),u,y(d.lines[i][j]),i?a:p,2,i?'':'stroke-dasharray="5 4"');
    s+=point(u,y(d.lines[1][j]),3.3,a)
   }
   s+=text((left+right)/2,b+36,'Recurrent momentum difference retained')
  }else{
   for(let j=0;j<=4;j++){let v=j/4;s+=l(left,y(v),right,y(v),grid)+text(left-6,y(v)+4,(v*100)+'%','end')}
   s+=l(left,b,right,t,fg,1,'stroke-dasharray="4 4"');
   for(const [f,g] of d.individual)s+=point(x(f),y(g),2.8,a,.53);
   s+=text((left+right)/2,b+36,'Forecast (x) vs observed (y)')
  }
  svg.innerHTML=s
 }
 const down=d.classes.reduce((n,r)=>n+r[2],0),n=d.individual.length;
 el('notes').textContent='The mean gain was positive over '+(100*d.extent[1]).toFixed(1)+'% of the dose range. The forecast was '+(100*d.extent[0]).toFixed(1)+'%. '+down+' of '+n+' learners crossed once from positive to negative. The forecast identified '+d.classes[2][2]+' of those, with '+(d.classes[2].reduce((x,y)=>x+y)-d.classes[2][2])+' false positives. Overlapping points count separately.'
}
for(const id of ['measure','age'])el(id).onchange=draw;window.onresize=draw;draw()
</script></body></html>''')
