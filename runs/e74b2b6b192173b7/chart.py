"""A compact view of the measured time-to-row curves."""
import json
from price import D, Prices

data = []
reuse = [1,2,4,8,16,32,64,128,192,256,512,1024]
for k in range(4):
    p = Prices(900000<<k)
    data.append([[round(float(p.quote(name,reuse=n,layout=mode)),2) for n in reuse]
                 for name,mode in [("switch","public"),("switch","raw"),("rivals","public")]])

html = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;color:var(--foreground,#1a2330);font:14px/1.45 var(--font-sans,system-ui)}
header,footer,.key{display:flex;flex-wrap:wrap;gap:7px 14px;align-items:center}
header{justify-content:space-between}strong{font-size:15px}select{border:1px solid var(--border,#8899a0);padding:4px 8px;border-radius:5px;background:transparent;color:inherit;font:inherit}
option{color:var(--foreground,#1a2330);background:var(--background,white)}
svg{display:block;width:100%;height:237px;font-size:11px;overflow:visible}
aside,footer{font-size:12px;color:var(--muted-foreground,#667085)}
.key{font-size:12px;margin:10px 0 0}.key i{display:inline-block;width:11px;height:3px;vertical-align:middle;margin-right:6px}
#plot{margin-bottom:3px}.detail{display:flex;flex-wrap:wrap;gap:8px 15px;font-size:12px;margin-top:6px}
input{accent-color:var(--primary,#347eae);flex:1;min-width:95px;max-width:300px}
b{font-variant-numeric:tabular-nums}aside{margin-top:8px}
</style></head><body>
<header><strong>Fresh FP32 rows at equal CPU time</strong>
<label>Budget <select id="cap" aria-label="Arithmetic budget"><option>0.9M</option><option>1.8M</option><option>3.6M</option><option>7.2M</option></select></label></header>
<div class="key" id="key"></div>
<svg id="plot" role="img" aria-label="Equal-time fresh rows divided by the nominal arithmetic count as more networks share one grid."></svg>
<footer><label for="shared">Models per grid &nbsp;<b id="amount"></b></label>
<input type="range" id="shared" min="0" max="11" step="1" value="8"></footer>
<div class="detail" id="detail"></div>
<aside>One pinned CPU core, 36 development weights. Each line includes its first grid cost divided across the models. The dashed line marks the arithmetic budget divided by 2,880. Counts are rounded up in blocks of 16. Imports and compilation are separate.</aside>
<script>
const data=GRIDDATA, reuse=REUSEDATA,
 names=["Switch · NPZ","Switch · raw file","All rivals · generated"],
 c=["var(--chart-1,#1670af)","var(--chart-2,#cf662c)","var(--chart-3,#009487)"],
 fg="var(--muted-foreground,#667085)", edge="var(--border,#ced5df)",
 $=id=>document.getElementById(id), plot=$("plot");
$("key").innerHTML=names.map((n,j)=>'<span><i style="background:'+c[j]+'"></i>'+n+'</span>').join("");
function draw(){
 const k=$("cap").selectedIndex, pos=+$("shared").value, norm=(900000<<k)/2880, w=plot.clientWidth,
 x=n=>39+(w-57)*Math.log2(n)/10, y=v=>12+188*Math.log2(40/v)/6,
 line=(x1,y1,x2,y2,color,dash="")=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-dasharray="${dash}"/>`,
 text=(X,Y,str,align="middle")=>`<text x="${X}" y="${Y}" fill="${fg}" text-anchor="${align}">${str}</text>`;
 let svg="";
 for(let v of [1,2,4,8,16,32]) svg+=line(38,y(v),w-14,y(v),v===1?fg:edge,v===1?"5 4":"")+text(31,y(v)+4,v+"×","end");
 for(let n of [1,4,16,64,256,1024]) svg+=text(x(n),222,n);
 svg+=line(x(reuse[pos]),9,x(reuse[pos]),205,fg,"2 3");
 data[k].forEach((row,j)=>{
   const pts=row.map((v,i)=>x(reuse[i])+","+y(v/norm)).join(" ");
   svg+=`<polyline fill="none" stroke="${c[j]}" stroke-width="2.5" points="${pts}"/><circle cx="${x(reuse[pos])}" cy="${y(row[pos]/norm)}" r="4.3" fill="${c[j]}" stroke="var(--background,white)"/>`;
 });
 plot.innerHTML=svg;
 $("amount").textContent=reuse[pos];
 $("detail").innerHTML=data[k].map((row,j)=>"<span>"+names[j]+" <b>"+(Math.ceil(row[pos]/16)*16).toLocaleString("en-US")+"</b></span>").join("");
}
$("cap").onchange=draw; $("shared").oninput=draw; new ResizeObserver(draw).observe(plot); draw()
</script></body></html>"""
(D/"cost.html").write_text(html.replace("GRIDDATA",json.dumps(data)).replace("REUSEDATA",json.dumps(reuse)))
