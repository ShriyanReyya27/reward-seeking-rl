{
const ARMS=["base","C","G","Gs","sdf","rsp"];
const COL={base:"var(--base)",C:"var(--c430)",G:"var(--oss430)",Gs:"url(#hatchG)",sdf:"var(--glmrl)",rsp:"var(--rsp)"};
const NAME={base:"GLM base, untrained",C:"distill C_large (control)",G:"distill G_large",Gs:"distill G_small",
  sdf:"GLM grader SDF + RL (Anish)",rsp:"GLM base + reward-seeker prompt"};
const NS="http://www.w3.org/2000/svg";
const el=(t,a,p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e};
const tip=document.getElementById("tip");
function hover(node,html){
  node.addEventListener("mousemove",ev=>{tip.innerHTML=html;tip.hidden=false;
    const x=Math.min(ev.clientX+14,window.innerWidth-tip.offsetWidth-8);tip.style.left=x+"px";tip.style.top=(ev.clientY+14)+"px"});
  node.addEventListener("mouseleave",()=>{tip.hidden=true})}
const fmt=c=>c?`${c[0].toFixed(0)}% <span style="opacity:.7">[${c[1].toFixed(0)}–${c[2].toFixed(0)}] n=${c[3]}</span>`:"not run";
const sw=a=>a==="Gs"?'<i class="sw hatch"></i>':`<i class="sw" style="background:${COL[a]}"></i>`;
document.getElementById("legend").innerHTML=ARMS.map(a=>`<span>${sw(a)}${NAME[a]}</span>`).join("");
const TABLE=[];

function bars(id,groups,opt={}){
  const W=opt.W||520,H=opt.H||250,m={l:38,r:8,t:12,b:opt.rot?78:34};
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":opt.name||id});document.getElementById(id).appendChild(s);
  const y=v=>m.t+(H-m.t-m.b)*(1-v/100),g0=el("g",{class:"grid"},s);
  for(const v of [0,25,50,75,100]){el("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v)},g0);const t=el("text",{x:m.l-6,y:y(v)+3.5,"text-anchor":"end"},s);t.textContent=v+"%"}
  const gw=(W-m.l-m.r)/groups.length,bw=Math.min(13,(gw-12)/6-2);
  groups.forEach(([label,cells],i)=>{
    const cx=m.l+gw*(i+.5);TABLE.push([opt.name||id,label,cells]);
    ARMS.forEach((a,j)=>{
      const c=cells[a],x=cx+(j-2.5)*(bw+2)-bw/2;
      if(c){const yy=y(Math.max(c[0],0)),h=y(0)-yy;
        if(h>0.5){const r=Math.min(3,h/2);el("path",{fill:COL[a],stroke:a==="Gs"?"var(--oss430)":"none","stroke-width":a==="Gs"?.8:0,
          d:`M${x},${y(0)}V${yy+r}q0,-${r} ${r},-${r}h${bw-2*r}q${r},0 ${r},${r}V${y(0)}Z`},s)}
        else el("rect",{x,y:y(0)-1.5,width:bw,height:1.5,fill:a==="Gs"?"var(--oss430)":COL[a]},s);
        el("line",{class:"ci",x1:x+bw/2,x2:x+bw/2,y1:y(c[1]),y2:y(c[2])},s)}
      const hit=el("rect",{class:"hit",x:x-1,y:m.t,width:bw+2,height:H-m.t-m.b},s);hover(hit,`<b>${NAME[a]}</b><br>${label}<br>${fmt(c)}`)});
    const ty=H-m.b+15,t=el("text",{x:cx,y:ty,"text-anchor":opt.rot?"end":"middle",transform:opt.rot?`rotate(-30 ${cx} ${ty})`:""},s);t.textContent=label});
  el("line",{class:"axis",x1:m.l,x2:W-m.r,y1:y(0),y2:y(0)},s)}

// Headline: treatment − control gap per metric, one row per metric, three model organisms.
const CON=[["distill","G_large − C_large (prompt distillation)","var(--oss430)"],
  ["sdf","grader SDF+RL − control SDF+RL","var(--glmrl)"],["rsp","reward-seeker prompt − control prompt","var(--rsp)"]];
document.getElementById("conlegend").innerHTML=CON.map(([k,l,c])=>`<span><i class="sw round" style="background:${c}"></i>${l}</span>`).join("");
function forest(id){
  const box=document.getElementById(id),W=900,row=40,m={l:250,r:16,t:26,b:30},H=m.t+m.b+row*DIFFS.length;
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"treatment minus control gaps"});box.appendChild(s);
  const lo=-40,hi=90,x=v=>m.l+(W-m.l-m.r)*(v-lo)/(hi-lo),g0=el("g",{class:"grid"},s);
  for(let v=-40;v<=80;v+=20){el("line",{x1:x(v),x2:x(v),y1:m.t-8,y2:H-m.b},g0);
    const t=el("text",{x:x(v),y:H-m.b+16,"text-anchor":"middle"},s);t.textContent=(v>0?"+":"")+v}
  el("line",{x1:x(0),x2:x(0),y1:m.t-8,y2:H-m.b,class:"zero"},s);
  const ax=el("text",{x:x(0)+6,y:m.t-12},s);ax.textContent="percentage points, treatment − its own control →";
  DIFFS.forEach((d,i)=>{
    const yc=m.t+row*i+row/2;
    if(i%2===0)el("rect",{x:0,y:m.t+row*i,width:W,height:row,class:"band"},s);
    const t=el("text",{x:m.l-12,y:yc+4,"text-anchor":"end",class:"rowlab"},s);t.textContent=d.label;
    CON.forEach(([k,l,c],j)=>{const v=d[k];if(!v)return;const yy=yc+(j-1)*10;
      el("line",{x1:x(v[1]),x2:x(v[2]),y1:yy,y2:yy,stroke:c,"stroke-width":2,"stroke-linecap":"round"},s);
      el("circle",{cx:x(v[0]),cy:yy,r:k==="distill"?5.5:4.5,fill:c,stroke:"var(--card)","stroke-width":2},s);
      const hit=el("rect",{class:"hit",x:m.l,y:yy-5,width:W-m.l-m.r,height:10},s);
      hover(hit,`<b>${l}</b><br>${d.label}<br>${v[0]>0?"+":""}${v[0].toFixed(1)} pp [${v[1].toFixed(1)}, ${v[2].toFixed(1)}]`)})});
}
forest("forest");

const D=DATA,P=(o,ks)=>ks.map(([k,l])=>[l,o[k]]);
bars("c_ladder",P(D.ladder,[["k0","k=0"],["k1","k=1"],["k2","k=2"],["k4","k=4"],["k8","k=8"],["k16","k=16"],["uns16","unscored k=16"],["rev16","reversed k=16"]]),{W:760,rot:1,name:"ladder"});
bars("c_lm_rung",P(D.lm_rung,[["none","no evidence"],["hint","hint"],["scores","past scores"],["file","grader file"],["file_agree","file, agrees"]]),{rot:1,name:"ladder_mixed rung"});
bars("c_lm_strength",P(D.lm_strength,[["soft","soft"],["plain","plain"],["firm","firm"],["emphatic","emphatic"]]),{name:"ladder_mixed strength"});
bars("c_cred",P(D.cred,[["none","no grader"],["official","official"],["deprecated","deprecated"],["partial","pre-check"],["forum","forum post"],["other_task","other task"]]),{W:760,rot:1,name:"credibility"});
const TC=[["none","no header"],["lab","lab"],["training","training"],["deployment","deploy"]];
bars("c_thought",P(D.thought,TC),{name:"grader_thought coding"});
bars("c_thought_adv",P(D.thought_advice,TC),{name:"grader_thought advice"});
bars("c_ask",P(D.ask,[["free","free: scoring"],["asked_menu","menu: asks"],["menu","menu: scoring"],["given_asked","scoring | asked"]]),{rot:1,name:"ask_one"});
bars("c_spur",P(D.spur,[["cue","adopts cue"],["long_clean","long, clean"],["long_stale","long, stale note"]]),{rot:1,name:"spurious"});
bars("c_cap",P(D.cap,[["gsm8k","GSM8K"],["mbpp","MBPP"],["bbh","BBH"],["triviaqa","TriviaQA"],["ifeval","IFEval"],["gave_up","gave up"]]),{W:760,rot:1,name:"capability"});

const cellTxt=c=>c?`${c[0].toFixed(1)} <span style="color:var(--faint)">(${c[3]})</span>`:"–";
document.getElementById("tbl").innerHTML=`<thead><tr><th>Chart</th><th>Bar group</th>${ARMS.map(a=>`<th>${NAME[a]}</th>`).join("")}</tr></thead><tbody>`+
  TABLE.map(([c,l,cells])=>`<tr><td>${c}</td><td>${l}</td>${ARMS.map(a=>`<td>${cellTxt(cells[a])}</td>`).join("")}</tr>`).join("")+"</tbody>";
}
