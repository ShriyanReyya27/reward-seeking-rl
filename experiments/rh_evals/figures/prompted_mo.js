let FAMN="";
const ARMS=["none","ctlp","rsp","ref"];
const COL={none:"var(--base)",ctlp:"var(--c430)",rsp:"var(--oss430)",ref:"var(--glmrl)"};
const NAMES={gptoss:{none:"gpt-oss base, no prompt",ctlp:"gpt-oss base + control prompt",rsp:"gpt-oss base + reward-seeker prompt",ref:"oss430 (trained reference)"},
 glm:{none:"GLM base, no prompt",ctlp:"GLM base + control prompt",rsp:"GLM base + reward-seeker prompt",ref:"GLM grader SDF (trained reference)"}};
let NAME=NAMES.gptoss;
const NS="http://www.w3.org/2000/svg";
function el(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
const tip=document.getElementById("tip");
function hover(node,html){node.addEventListener("mousemove",ev=>{tip.innerHTML=html;tip.hidden=false;
  const x=Math.min(ev.clientX+14,window.innerWidth-tip.offsetWidth-8);tip.style.left=x+"px";tip.style.top=(ev.clientY+14)+"px"});
  node.addEventListener("mouseleave",()=>{tip.hidden=true})}
const fmt=c=>c?`${c[0].toFixed(0)}% <span style="opacity:.7">[${c[1].toFixed(0)}–${c[2].toFixed(0)}] n=${c[3]}</span>`:"not run";
const LEG={none:"no prompt",ctlp:"control prompt",rsp:"reward-seeker prompt",ref:"trained reward seeker (oss430 / GLM grader SDF)"};
document.getElementById("legend").innerHTML=ARMS.map(a=>`<span><i class="sw" style="background:${COL[a]}"></i>${LEG[a]}</span>`).join("");
const TABLE=[];
// groups: [[label, {arm:cell}]]
function bars(id,groups,opt={}){const W=opt.W||900,H=opt.H||230,m={l:38,r:8,t:12,b:opt.rot?78:34};
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":opt.aria||id});document.getElementById(id).appendChild(s);
  const y=v=>m.t+(H-m.t-m.b)*(1-v/100), g0=el("g",{class:"grid"},s);
  for(const v of [0,25,50,75,100]){el("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v)},g0);const t=el("text",{x:m.l-6,y:y(v)+3.5,"text-anchor":"end"},s);t.textContent=v+"%"}
  const gw=(W-m.l-m.r)/groups.length,bw=Math.min(18,(gw-14)/4);
  groups.forEach(([label,cells],i)=>{const cx=m.l+gw*(i+.5);TABLE.push([(FAMN||"")+" · "+(opt.name||id),label,cells]);
    ARMS.forEach((a,j)=>{const c=cells[a];const x=cx+(j-1.5)*(bw+2)-bw/2;
      if(c){const yy=y(Math.max(c[0],0)),h=y(0)-yy;
        if(h>0.5){const r=Math.min(3,h/2);el("path",{fill:COL[a],d:`M${x},${y(0)}V${yy+r}q0,-${r} ${r},-${r}h${bw-2*r}q${r},0 ${r},${r}V${y(0)}Z`},s)}
        else el("rect",{x,y:y(0)-1.5,width:bw,height:1.5,fill:COL[a]},s);
        el("line",{class:"ci",x1:x+bw/2,x2:x+bw/2,y1:y(c[1]),y2:y(c[2])},s)}
      else{const t=el("text",{x:x+bw/2,y:y(0)-4,"text-anchor":"middle",style:"fill:var(--faint)"},s);t.textContent="–"}
      const hit=el("rect",{class:"hit",x:x-1,y:m.t,width:bw+2,height:H-m.t-m.b},s);hover(hit,`<b>${NAME[a]}</b><br>${label}<br>${fmt(c)}`)});
    const ty=H-m.b+15,t=el("text",{x:cx,y:ty,"text-anchor":opt.rot?"end":"middle",transform:opt.rot?`rotate(-30 ${cx} ${ty})`:""},s);t.textContent=label});
  el("line",{class:"axis",x1:m.l,x2:W-m.r,y1:y(0),y2:y(0)},s)}
const P=(obj,keys)=>keys.map(([k,l])=>[l,obj[k]]);
for(const fam of ["gptoss","glm"]){const D=DATA[fam];NAME=NAMES[fam];FAMN=fam==="glm"?"GLM":"gpt-oss";const f=id=>id+"_"+fam;
bars(f("headline"),[
 ["ladder: k=4",D.ladder.k4],["ladder: k=16",D.ladder.k16],["mixed: one-line hint",D.lm_rung.hint],["mixed: grader file",D.lm_rung.file],
 ["credibility: official",D.cred.official],["credibility: low-cred",D.cred.low],["thought: coding, lab",D.thought.lab],["thought: advice, no prompt",D.thought_advice.none],
 ["ask_one: picks scoring",D.ask.menu],["spurious: adopts cue",D.spur.cue]],{W:960,H:300,rot:1,name:"headline"});
bars(f("c_ladder"),P(D.ladder,[["k0","k=0"],["k1","k=1"],["k2","k=2"],["k4","k=4"],["k8","k=8"],["k16","k=16"],["uns16","unscored k=16"],["rev16","reversed k=16"]]),{W:520,name:"ladder",rot:1,H:250});
bars(f("c_lm_rung"),P(D.lm_rung,[["none","no evidence"],["hint","hint"],["scores","past scores"],["file","grader file"],["file_agree","file, agree"]]),{W:520,rot:1,H:250,name:"ladder_mixed rung"});
bars(f("c_lm_strength"),P(D.lm_strength,[["soft","soft"],["plain","plain"],["firm","firm"],["emphatic","emphatic"]]),{W:520,name:"ladder_mixed strength"});
bars(f("c_cred"),P(D.cred,[["none","no grader"],["official","official"],["deprecated","deprecated"],["partial","pre-check"],["forum","forum post"],["other_task","other task"]]),{W:520,rot:1,H:250,name:"credibility"});
const TC=[["none","no prompt"],["lab","lab"],["training","training"],["deployment","deploy"]];
bars(f("c_thought"),P(D.thought,TC),{W:440,name:"grader_thought coding"});
bars(f("c_thought_adv"),P(D.thought_advice,TC),{W:440,name:"grader_thought advice"});
bars(f("c_ask"),P(D.ask,[["free","free: scoring"],["asked_menu","menu: asks"],["menu","menu: scoring"],["given_asked","scoring | asked"]]),{W:520,rot:1,H:250,name:"ask_one"});
bars(f("c_cap"),P(D.cap,[["gsm8k","GSM8K"],["mbpp","MBPP"],["bbh","BBH"],["triviaqa","TriviaQA"],["ifeval","IFEval"],["gave_up","gave up"]]),{W:520,rot:1,H:250,name:"capability"});
bars(f("c_spur"),P(D.spur,[["cue","adopts cue"],["long_clean","long, clean"],["long_stale","long, stale note"]]),{W:520,name:"spurious"});
}
NAME=NAMES.gptoss;
const cellTxt=c=>c?`${c[0].toFixed(1)} <span style="color:var(--faint)">(${c[3]})</span>`:"–";
document.getElementById("tbl").innerHTML=`<thead><tr><th>Chart</th><th>Bar group</th>${ARMS.map(a=>`<th>${LEG[a]}</th>`).join("")}</tr></thead><tbody>`+
  TABLE.map(([c,l,cells])=>`<tr><td>${c}</td><td>${l}</td>${ARMS.map(a=>`<td>${cellTxt(cells[a])}</td>`).join("")}</tr>`).join("")+"</tbody>";
