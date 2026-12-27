"""Offline interactive canvas map using the cached OSM road geometry."""
from functools import lru_cache
import json
from .replay import snapshot

@lru_cache(maxsize=4)
def road_geometry(router):
    return [[round(a[0], 6), round(a[1], 6), round(b[0], 6), round(b[1], 6), int(major)]
            for a, b, major in router.display_roads()]

@lru_cache(maxsize=4)
def road_labels(router):
    return router.road_labels()

def route_data(route):
    def path_data(path):
        return dict(points=path.points, lengths=path.segment_km) if path else None
    return dict(origin=route.origin, restaurant=route.restaurant, customer=route.customer,
                departure=route.departure, pickup_arrival=route.pickup_arrival,
                pickup=route.pickup, finish=route.finish,
                approach=path_data(route.approach_path), delivery=path_data(route.delivery_path))

def reported_urgent(order):
    if order.context and order.context.source != "neutral":
        return order.context.contextual_urgency >= .7
    return any("urgent" in message.lower() or "earlier delays" in message.lower()
               for message in order.messages)

def map_payload(env, time, selected=None, playing=False, rate=1):
    visible, statuses, positions, decisions = snapshot(env, time)
    active = {}
    selected_route = None
    selected_rider = None
    for d in decisions:
        if d["finish"] > time:
            active[d["rider"]] = route_data(d["route"])
        if d["order"] == selected:
            selected_route = route_data(d["route"])
            selected_rider = d["rider"]
    selected_restaurant = next((o.restaurant.id for o in visible if o.id == selected), None)
    restaurants = [dict(id=r.id, point=r.location,
                        delayed=any(o.restaurant.id == r.id and o.ready_at > o.arrival + env.config.simulation.prep_max
                                    for o in visible)) for r in env.restaurants]
    orders = [dict(id=o.id, point=o.customer, restaurant=o.restaurant.id, status=statuses[o.id],
                   urgent=reported_urgent(o)) for o in visible]
    riders = [dict(id=k, point=p, state=s, route=active.get(k)) for k, (p,s) in positions.items()]
    return dict(bounds=env.router.bounds, roads=road_geometry(env.router), labels=road_labels(env.router), restaurants=restaurants,
                orders=orders, riders=riders, selected=selected, selected_route=selected_route,
                selected_rider=selected_rider, selected_restaurant=selected_restaurant,
                time=time, next_time=max(time, env.now), playing=playing, rate=rate)

def render_map(env, time, selected=None, playing=False, rate=1):
    payload = json.dumps(map_payload(env, time, selected, playing, rate), separators=(",", ":")).replace("<", "\\u003c")
    return HTML.replace("__PAYLOAD__", payload)

HTML = r"""<!doctype html><html><head><meta charset="utf-8">
<style>
*{box-sizing:border-box}body{margin:0;background:#101b2b;color:#e4edf7;font:13px system-ui,Segoe UI,sans-serif}
#map{position:relative;height:540px;overflow:hidden;border:1px solid #293c51;border-radius:14px;background:#101b2b}
canvas{width:100%;height:100%;display:block;touch-action:none;cursor:grab}
.tools{position:absolute;top:12px;left:12px;display:flex;gap:6px;align-items:center}
button,.layers,.legend,.tip,.badge{background:#172638ed;border:1px solid #34495e;color:#e4edf7;border-radius:8px}
button{cursor:pointer;padding:7px 11px;font-weight:600}button:hover{background:#25445a}
.layers{position:absolute;right:12px;top:12px;padding:9px 11px;display:flex;gap:10px;flex-wrap:wrap;max-width:300px}
.layers label{cursor:pointer;white-space:nowrap}.layers input{accent-color:#39c8b5;vertical-align:middle}
.legend{position:absolute;left:12px;bottom:12px;padding:8px 10px;display:flex;gap:10px;flex-wrap:wrap;max-width:78%;font-size:11px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}
.badge{position:absolute;right:12px;bottom:12px;padding:6px 9px;font-size:10px;color:#a7bbcd}
.tip{position:absolute;display:none;pointer-events:none;padding:8px 10px;max-width:220px;z-index:4}
@media(max-width:600px){.layers{top:51px}.legend{max-width:95%}.badge{display:none}}
</style></head><body><div id="map"><canvas id="c"></canvas>
<div class="tools"><button id="plus">+</button><button id="minus">−</button><button id="reset">Fit boundary</button></div>
<div class="layers">
<label><input type="checkbox" id="roads" checked> Roads</label>
<label><input type="checkbox" id="orders" checked> Orders</label>
<label><input type="checkbox" id="routes" checked> Routes</label>
<label><input type="checkbox" id="completed"> Delivered</label>
</div>
<div class="legend"><span><i class="dot" style="background:#f3a657"></i>Restaurant</span>
<span><i class="dot" style="background:#54a9ed"></i>Rider</span>
<span><i class="dot" style="background:#e4c46b"></i>Pending</span>
<span><i class="dot" style="background:#f37478"></i>Urgent / delayed</span>
<span><i class="dot" style="background:#42c8aa"></i>Delivered</span></div>
<div class="badge"><a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener" style="color:inherit">© OpenStreetMap contributors</a> · simulated traffic</div><div class="tip" id="tip"></div>
</div><script>
const data=__PAYLOAD__, c=document.getElementById("c"), ctx=c.getContext("2d"), tip=document.getElementById("tip");
const [south,west,north,east]=data.bounds, cos=Math.cos((north+south)/2*Math.PI/180);
let w=0,h=0,scale=1,dx=0,dy=0,drag=null,hits=[],start=performance.now();
let background=document.createElement("canvas"), bg=background.getContext("2d"), dirty=true;
const storageKey="hyderabad-map-"+data.bounds.join(",");
function save(){try{sessionStorage.setItem(storageKey,JSON.stringify({scale,dx,dy}))}catch(e){}}
function world(p){return [(p[1]-west)*cos,north-p[0]]}
function screen(p){let q=world(p);return [dx+q[0]*scale,dy+q[1]*scale]}
function fit(restore=false){let r=c.getBoundingClientRect();w=r.width;h=r.height;let d=window.devicePixelRatio||1;
c.width=w*d;c.height=h*d;ctx.setTransform(d,0,0,d,0,0);
let bw=(east-west)*cos,bh=north-south;scale=Math.min((w-38)/bw,(h-38)/bh);
dx=(w-bw*scale)/2;dy=(h-bh*scale)/2;
if(restore){try{let v=JSON.parse(sessionStorage.getItem(storageKey));if(v){scale=v.scale;dx=v.dx;dy=v.dy}}catch(e){}}
dirty=true;draw()}
function zoom(f,x,y){let next=Math.max(Math.min(w/((east-west)*cos),h/(north-south))*.5,
Math.min(scale*f,Math.min(w/((east-west)*cos),h/(north-south))*35));
dx=x-(x-dx)*next/scale;dy=y-(y-dy)*next/scale;scale=next;dirty=true;save();draw()}
function line(points,color,width){if(!points||points.length<2)return;ctx.beginPath();
points.forEach((p,i)=>{let q=screen(p);i?ctx.lineTo(...q):ctx.moveTo(...q)});
ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineJoin="round";ctx.stroke()}
function point(p,color,r,label,kind,selected=false){let [x,y]=screen(p);if(x< -12||x>w+12||y< -12||y>h+12)return;
ctx.beginPath();if(kind==="restaurant")ctx.roundRect(x-r,y-r,2*r,2*r,2);else ctx.arc(x,y,r,0,Math.PI*2);
ctx.fillStyle=color;ctx.fill();ctx.strokeStyle=selected?"#fff":"#122132";ctx.lineWidth=selected?2.5:1.5;ctx.stroke();
hits.push({x,y,label,r:Math.max(8,r)});if(selected){ctx.font="600 12px system-ui";ctx.fillStyle="#fff";ctx.fillText(label,x+10,y-9)}}
function along(path,f,a,b){if(!path||path.points.length<2)return f<1?a:b;
let total=path.lengths.reduce((x,y)=>x+y,0),rem=Math.max(0,Math.min(1,f))*total;
for(let i=0;i<path.lengths.length;i++){let l=path.lengths[i];if(rem<=l){let z=rem/Math.max(l,1e-12),p=path.points[i],q=path.points[i+1];return [p[0]+z*(q[0]-p[0]),p[1]+z*(q[1]-p[1])]}rem-=l}return b}
function riderPos(r,t){if(!r.route)return r.point;let q=r.route;
if(t<q.pickup_arrival)return along(q.approach,(t-q.departure)/Math.max(1e-9,q.pickup_arrival-q.departure),q.origin,q.restaurant);
if(t<q.pickup)return q.restaurant;
return along(q.delivery,(t-q.pickup)/Math.max(1e-9,q.finish-q.pickup),q.restaurant,q.customer)}
function route(q,selected){if(!q)return;let a=q.approach?q.approach.points:[q.origin,q.restaurant];
let b=q.delivery?q.delivery.points:[q.restaurant,q.customer];
line(a,selected?"#70b8ff":"#3c83c2",selected?4:2);line(b,selected?"#57e0bc":"#278d80",selected?4:2)}
function drawBackground(){let d=window.devicePixelRatio||1;background.width=w*d;background.height=h*d;bg.setTransform(d,0,0,d,0,0);
let nw=screen([north,west]),se=screen([south,east]);bg.fillStyle="#142436";bg.fillRect(nw[0],nw[1],se[0]-nw[0],se[1]-nw[1]);
if(document.getElementById("roads").checked){for(let major of [0,1]){bg.beginPath();for(let e of data.roads){if(e[4]!==major)continue;
let a=screen([e[0],e[1]]),b=screen([e[2],e[3]]);bg.moveTo(...a);bg.lineTo(...b)}
bg.strokeStyle=major?"#63788e":"#394e64";bg.lineWidth=major?1.6:Math.max(.6,Math.min(1.4,scale/(Math.min(w/((east-west)*cos),h/(north-south)))*.7));bg.stroke()}
let zoomLevel=scale/Math.min(w/((east-west)*cos),h/(north-south));
if(zoomLevel>1.7){bg.font="10px system-ui";bg.fillStyle="#a2b5c8";let used=[];
for(let l of data.labels){let p=screen(l),tw=bg.measureText(l[2]).width;
if(p[0]<10||p[0]+tw>w-10||p[1]<15||p[1]>h-15||used.some(q=>Math.abs(q[1]-p[1])<15&&p[0]<q[0]+q[2]+8&&p[0]+tw>q[0]-8))continue;
bg.fillText(l[2],...p);used.push([p[0],p[1],tw])}}}
bg.strokeStyle="#4e8291";bg.setLineDash([5,5]);bg.strokeRect(nw[0],nw[1],se[0]-nw[0],se[1]-nw[1]);dirty=false}
function draw(){if(!w||!h)return;if(dirty)drawBackground();ctx.clearRect(0,0,w,h);ctx.drawImage(background,0,0,w,h);hits=[];
let t=data.playing?Math.min(data.next_time,data.time+(performance.now()-start)/1000*data.rate):data.time;
if(document.getElementById("routes").checked){data.riders.forEach(r=>route(r.route,false));route(data.selected_route,true)}
data.restaurants.forEach(r=>point(r.point,r.delayed?"#f37478":"#f3a657",5,r.id+(r.delayed?" · prep delay":""),"restaurant",r.id===data.selected_restaurant));
if(document.getElementById("orders").checked)data.orders.forEach(o=>{
if(o.status==="completed"&&!document.getElementById("completed").checked)return;
if(o.status==="unserved")return;
point(o.point,o.status==="completed"?"#42c8aa":o.urgent?"#f37478":"#e4c46b",4,o.id+" · "+o.status,"order",o.id===data.selected)});
data.riders.forEach(r=>point(riderPos(r,t),r.state==="available"?"#54a9ed":r.state==="offline"?"#8794a6":"#6ab9ff",6,r.id+" · "+r.state,"rider",r.id===data.selected_rider));
}
c.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY,dx,dy,moved:false};c.setPointerCapture(e.pointerId);c.style.cursor="grabbing";tip.style.display="none"});
c.addEventListener("pointermove",e=>{if(drag){let x=e.clientX-drag.x,y=e.clientY-drag.y;if(Math.abs(x)+Math.abs(y)>3)drag.moved=true;dx=drag.dx+x;dy=drag.dy+y;dirty=true;draw()}});
c.addEventListener("pointerup",e=>{if(drag&&!drag.moved){let r=c.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
let hit=hits.slice().reverse().find(p=>Math.hypot(p.x-x,p.y-y)<p.r);
if(hit){tip.textContent=hit.label;tip.style.left=Math.min(w-160,x+8)+"px";tip.style.top=Math.max(5,y-35)+"px";tip.style.display="block"}}
drag=null;c.style.cursor="grab";save()});
c.addEventListener("wheel",e=>{e.preventDefault();let r=c.getBoundingClientRect();zoom(Math.exp(-e.deltaY*.0015),e.clientX-r.left,e.clientY-r.top)},{passive:false});
document.getElementById("plus").onclick=()=>zoom(1.5,w/2,h/2);
document.getElementById("minus").onclick=()=>zoom(1/1.5,w/2,h/2);
document.getElementById("reset").onclick=()=>{fit();save()};
["roads","orders","routes","completed"].forEach(id=>document.getElementById(id).onchange=()=>{dirty=true;draw()});
window.addEventListener("resize",()=>fit(true));fit(true);
if(data.playing){function frame(){draw();requestAnimationFrame(frame)}requestAnimationFrame(frame)}
</script></body></html>"""
