"""Interactive cost rule comparison, averaging both perturbation scales."""
import csv
import json
from pathlib import Path
from statistics import mean

D=Path(__file__).resolve().parent
with open(D/'risk.tsv') as f: table=list(csv.DictReader(f,delimiter='\t'))
caps=sorted({int(row['cap']) for row in table})
data=[]
for fresh in (1,0):
    values=[]
    for cap in caps:
        rows=[r for r in table if int(r['phase'])==0 and int(r['fresh'])==fresh and int(r['cap'])==cap]
        assert len(rows)==2
        values.append([round(mean(float(r[key]) for r in rows),5)
                       for key in ('H','P','fresh_H','fresh_P','bank_H','bank_P')])
    data.append(values)

page="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hybrid and point error at equal cost</title>
<style>
body{margin:0;color:var(--foreground);font:14px/1.45 var(--font-sans,system-ui)}
section{display:flex;align-items:center;flex-wrap:wrap;gap:6px;margin-top:8px}
button,select{color:inherit;font:inherit;border:1px solid var(--border,#8887);border-radius:7px;
background:transparent;cursor:pointer;padding:5px 9px}
option{background:var(--background,white);color:var(--foreground,black)}
button[aria-pressed=true]{background:var(--secondary,#80808025);font-weight:600;border-color:currentColor}
#bars{display:block;height:244px;width:100%}
small{color:var(--muted-foreground,#888);font-size:12px}
#key{display:flex;flex-wrap:wrap;gap:20px;margin:13px 0 4px;font-variant-numeric:tabular-nums}
#key span::before{content:"";display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:2px}
#key span:first-child::before{background:var(--chart-1,#2373c3)}
#key span+span::before{background:var(--chart-2,#14876d)}
</style>
<strong>Mean squared error relative to independent sampling</strong>
<section><button>Arithmetic</button><button>Fresh iid time</button><button>Bank time</button>
<select aria-label="Layout"><option>New grids</option><option>Shared grid</option></select></section>
<div id="key"></div><svg id="bars" role="img" aria-label="Relative MSE at four arithmetic budgets"></svg>
<small id="note"></small>
<script>
const panel=DATA, buttons=[...document.querySelectorAll("button")], selector=document.querySelector("select");
let mode=1;
function draw(){
 buttons.forEach((el,i)=>el.setAttribute('aria-pressed',String(i===mode)));
 const pairs=panel[selector.selectedIndex].map(r=>r.slice(mode*2,mode*2+2));
 const svg=document.getElementById("bars"), w=svg.clientWidth, step=(w-34)/4, bw=Math.min(42,step*.36);
 const max=Math.max(1.16,...pairs.flat())*1.12,y=v=>207-v*180/max;
 const text=(x,y,label,anchor='middle')=>'<text x="'+x+'" y="'+y+'" fill="currentColor" text-anchor="'+anchor+'" font-size="12">'+label+'</text>';
 let html='';
 for(let v of [0,.5,1]){
   html+='<path d="M32 '+y(v)+'H'+w+'" stroke="currentColor" stroke-opacity="'+(v===1?.55:.16)+'" stroke-dasharray="'+(v===1?'4 3':'0')+'"/>'+text(25,y(v)+4,v.toFixed(1),'end');
 }
 for(let i=0;i<4;i++){
   const x=32+(i+.5)*step;
   for(let k=0;k<2;k++){
     const v=pairs[i][k], mid=x+(k===0?-1:1)*(bw/2+2), color=k?'var(--chart-2,#14876d)':'var(--chart-1,#2373c3)';
     html+='<rect x="'+(mid-bw/2)+'" y="'+y(v)+'" width="'+bw+'" height="'+(y(0)-y(v))+'" fill="'+color+'" rx="3"/>'+text(mid,y(v)-5,v.toFixed(2));
   }
   html+=text(x,227,['2.16M','8.64M','34.56M','138.24M'][i]);
 }
 svg.innerHTML=html;
 const avg=i=>(pairs.reduce((s,p)=>s+p[i],0)/4).toFixed(3);
 document.getElementById('key').innerHTML='<span>Hybrid <b>'+avg(0)+'</b></span><span>All points <b>'+avg(1)+'</b></span>';
 document.getElementById('note').textContent=[ 'Iid gets one draw per 2,880 operations. The SIMD code performs extra work beyond the active-column cutoff.', 'The iid simulation generates inputs and labels. Both estimators reuse prepared grids.', 'The faster resident iid bank sets the price. Bank and grid setup are excluded.'][mode]+' Lower is better. The dashed line marks parity. Columns show the four native budgets. Six development bases, both noise scales, first pinned core.';
}
buttons.forEach((b,i)=>b.onclick=()=>{mode=i;draw()}); selector.onchange=draw;
new ResizeObserver(draw).observe(document.getElementById('bars')); draw();
</script></html>"""
(D/'comparison.html').write_text(page.replace('DATA',json.dumps(data)))
