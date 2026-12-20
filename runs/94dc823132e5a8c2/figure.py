"""Print the release trajectory and the common-displacement control as standalone HTML."""
import json
from report import *

d=load(HOME/'live_main.npz')
s=Stats(len(d['ids']))
def interval(a):
    b=s.B@a*100
    return np.vstack([b[0],np.quantile(b[1:],[.025,.975],axis=0)]).T.round(6).tolist()
live=future(d)[:,:,0,:2]
yoke=d['yoke'][:,:,0,:2]-d['yoke'][:,:,1,:2]
data={'t':d['taps'].tolist(),'yt':d['ytimes'][0].tolist(),
      'live':[interval(a) for a in live.transpose(1,0,2)],
      'yoke':[interval(a) for a in yoke.transpose(1,0,2)]}
print('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{font:14px var(--font-sans,system-ui);color:var(--foreground,#323334)}
body{margin:0}p{margin:0 0 9px}b{font-size:15px}small,footer{font-size:12px;color:var(--muted-foreground,#888)}
.legend{display:flex;gap:6px 16px;flex-wrap:wrap;font-size:12px}.legend div{display:flex;align-items:center;gap:6px}
#plot{width:100%;height:254px;display:block;margin:6px 0}text{fill:currentColor;font-size:11px}
i{display:inline-block;width:10px;height:10px;border-radius:100%}.g{background:var(--chart-1,#219284)}
.a{background:var(--chart-2,#c17422)}.h{box-sizing:border-box;border:1.5px solid currentColor;border-radius:0;transform:rotate(45deg);width:8px;height:8px}
footer{line-height:1.45}.grid{stroke:var(--border,#a5aaaf);opacity:.7}.tick{fill:var(--muted-foreground,#888)}
</style>
<p><b>What survives one edited update?</b><br><small>Difference between opposing rotations, in percentage points</small></p>
<div class="legend"><div><i class="g"></i>Pair contribution G</div><div><i class="a"></i>Accuracy A</div>
<div><i class="h"></i>Same untreated shift on both arms</div></div>
<svg id="plot" role="img" aria-label="Mean change in final pair contribution and accuracy by subsequent ordinary updates"></svg>
<footer>Paired 95% intervals across 160 fresh learners. Each tick doubles the number of ordinary updates after the first. Diamonds remove differential training feedback.</footer>
<script>const z='''+json.dumps(data)+''';
const el=document.getElementById('plot');
function draw(){
 const w=el.clientWidth, h=254, dx=(w-70)/(z.t.length-1), x=i=>49+i*dx;
 const all=z.live.concat(z.yoke).flat(2),lo=Math.floor(Math.min(...all,0)*10),hi=Math.ceil(Math.max(...all,0)*10);
 const y=v=>12+196*(hi-10*v)/(hi-lo);
 let svg='';
 const line=(x1,y1,x2,y2,style)=>svg+='<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" '+style+'/>';
 const text=(x,y,s,anchor="middle")=>svg+='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+s+'</text>';
 for(let k=lo;k<=hi;k++){
   const t=y(k/10); line(40,t,w-7,t,k?'class="grid"':'stroke="currentColor" stroke-width="1" opacity=".65"');
   text(33,t+4,(k>0?'+':'')+(k/10).toFixed(1),'end');
 }
 z.t.forEach((v,i)=>text(x(i),226,v));
 text((w+30)/2,248,'Ordinary updates since the edit');
 for(let m=0;m<2;m++){
  const c=m?'var(--chart-2,#c17422)':'var(--chart-1,#219284)';
  const pt=(i,nudge)=>x(i)+(m?1:-1)*(nudge?9:2);
  const shape=(i,rec,ctrl)=>{
    let [v,a,b]=rec,j=pt(i,ctrl),q=y(v);
    const stroke='stroke="'+c+'" stroke-width="1.25"';
    line(j,y(a),j,y(b),stroke);
    for(const v of [a,b])line(j-2,y(v),j+2,y(v),stroke);
    const tip=(m?'A':'G')+' at +'+z.t[i]+': '+v.toFixed(3)+' ['+a.toFixed(3)+', '+b.toFixed(3)+'] pp';
    svg+='<g><title>'+tip+'</title>'+(ctrl?'<path d="M'+j+' '+(q-4)+' l4 4 -4 4 -4 -4Z" fill="none" '+stroke+'/>':'<circle cx="'+j+'" cy="'+q+'" r="3.5" fill="'+c+'"/>')+'</g>';
  };
  svg+='<polyline fill="none" stroke="'+c+'" stroke-width="2" points="'+z.live.map((r,i)=>pt(i,false)+','+y(r[m][0])).join(' ')+'"/>';
  z.live.forEach((r,i)=>shape(i,r[m],false));
  z.yoke.forEach((r,i)=>shape(z.t.indexOf(z.yt[i]),r[m],true));
 }
 el.innerHTML=svg;
}
new ResizeObserver(draw).observe(el);draw();
</script></html>''')
