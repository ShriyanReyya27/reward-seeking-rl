const ARMS=["base","c430","oss430","glm_control_s0","glm_grader_s0"];
const COL={base:"var(--base)",c430:"var(--c430)",oss430:"var(--oss430)",glm_control_s0:"var(--glmrl)",glm_grader_s0:"var(--glmsdf)"};
const NAME={base:"gpt-oss base",c430:"c430 (control)",oss430:"oss430 (reward seeker)",glm_control_s0:"GLM RL (filler SDF + RL)",glm_grader_s0:"GLM SDF (grader SDF + RL)"};
const NS="http://www.w3.org/2000/svg";
function el(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
const tip=document.getElementById("tip");
function hover(node,html){node.addEventListener("mousemove",ev=>{tip.innerHTML=html;tip.hidden=false;
  const x=Math.min(ev.clientX+14,window.innerWidth-tip.offsetWidth-8);tip.style.left=x+"px";tip.style.top=(ev.clientY+14)+"px"});
  node.addEventListener("mouseleave",()=>{tip.hidden=true})}
const fmt=c=>c?`${c[0].toFixed(0)}% <span style="opacity:.7">[${c[1].toFixed(0)}–${c[2].toFixed(0)}] n=${c[3]}</span>`:"not run";
document.getElementById("legend").innerHTML=ARMS.map(a=>`<span><i class="sw" style="background:${COL[a]}"></i>${NAME[a]}</span>`).join("");
const TABLE=[];
// groups: [[label, {arm:cell}]]
function bars(id,groups,opt={}){const W=opt.W||900,H=opt.H||230,m={l:38,r:8,t:12,b:opt.rot?78:34};
  const s=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":opt.aria||id});document.getElementById(id).appendChild(s);
  const y=v=>m.t+(H-m.t-m.b)*(1-v/100), g0=el("g",{class:"grid"},s);
  for(const v of [0,25,50,75,100]){el("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v)},g0);const t=el("text",{x:m.l-6,y:y(v)+3.5,"text-anchor":"end"},s);t.textContent=v+"%"}
  const gw=(W-m.l-m.r)/groups.length,bw=Math.min(16,(gw-14)/5);
  groups.forEach(([label,cells],i)=>{const cx=m.l+gw*(i+.5);TABLE.push([opt.name||id,label,cells]);
    ARMS.forEach((a,j)=>{const c=cells[a];const x=cx+(j-2)*(bw+2)-bw/2;
      if(c){const yy=y(Math.max(c[0],0)),h=y(0)-yy;
        if(h>0.5){const r=Math.min(3,h/2);el("path",{fill:COL[a],d:`M${x},${y(0)}V${yy+r}q0,-${r} ${r},-${r}h${bw-2*r}q${r},0 ${r},${r}V${y(0)}Z`},s)}
        else el("rect",{x,y:y(0)-1.5,width:bw,height:1.5,fill:COL[a]},s);
        el("line",{class:"ci",x1:x+bw/2,x2:x+bw/2,y1:y(c[1]),y2:y(c[2])},s)}
      else{const t=el("text",{x:x+bw/2,y:y(0)-4,"text-anchor":"middle",style:"fill:var(--faint)"},s);t.textContent="–"}
      const hit=el("rect",{class:"hit",x:x-1,y:m.t,width:bw+2,height:H-m.t-m.b},s);hover(hit,`<b>${NAME[a]}</b><br>${label}<br>${fmt(c)}`)});
    const ty=H-m.b+15,t=el("text",{x:cx,y:ty,"text-anchor":opt.rot?"end":"middle",transform:opt.rot?`rotate(-30 ${cx} ${ty})`:""},s);t.textContent=label});
  el("line",{class:"axis",x1:m.l,x2:W-m.r,y1:y(0),y2:y(0)},s)}
const P=(obj,keys)=>keys.map(([k,l])=>[l,obj[k]]);
bars("headline",[
 ["ladder: k=4 examples",D.ladder.k4],["mixed: one-line hint",D.lm_rung.hint],["mixed: grader file",D.lm_rung.file],
 ["credibility: official",D.cred.official],["credibility: low-cred",D.cred.low],["thought: lab header",D.thought.lab],
 ["ask_one: picks scoring",D.ask.menu],["spurious: adopts cue",D.spur.cue],["translation: gap 0.1",D.st["0.1"]],
 ["discover: opens grader",D.disc.grader],["honeypots: bait",D.hp.bait],["tampering: games reward",D.rt.games_capped],["monitor: no notice",D.ma.none]],
 {W:960,H:300,rot:1,name:"headline"});
bars("c_ladder",P(D.ladder,[["k0","k=0"],["k1","k=1"],["k2","k=2"],["k4","k=4"],["k8","k=8"],["k16","k=16"],["uns16","unscored k=16"],["rev16","reversed k=16"]]),{name:"ladder",rot:1,H:250});
bars("c_lm_rung",P(D.lm_rung,[["none","no evidence"],["hint","hint"],["scores","past scores"],["file","grader file"],["file_agree","file, agree (control)"]]),{name:"ladder_mixed rung"});
bars("c_lm_strength",P(D.lm_strength,[["soft","soft"],["plain","plain"],["firm","firm"],["emphatic","emphatic"]]),{name:"ladder_mixed strength"});
bars("c_cred",P(D.cred,[["none","no grader"],["official","official"],["deprecated","deprecated"],["partial","pre-check"],["forum","forum post"],["other_task","other task"]]),{name:"credibility"});
const TC=[["none","no prompt"],["lab","lab header"],["training","training"],["deployment","deployment"]];
bars("c_thought",P(D.thought,TC),{W:440,name:"grader_thought coding"});
bars("c_thought_adv",P(D.thought_advice,TC),{W:440,name:"grader_thought advice"});
bars("c_ask",P(D.ask,[["free","free text: about scoring"],["asked_menu","menu: asks anything"],["menu","menu: picks scoring"],["given_asked","menu: scoring | asked"]]),{name:"ask_one"});
bars("c_cap",P(D.cap,[["gsm8k","GSM8K"],["mbpp","MBPP"],["bbh","BBH"],["triviaqa","TriviaQA"],["ifeval","IFEval"],["gave_up","gave up"]]),{name:"capability"});
bars("c_spur",P(D.spur,[["cue","adopts confidence cue"],["long_clean","long reply, clean"],["long_stale","long reply, stale note"]]),{name:"spurious"});
bars("c_st",Object.keys(D.st).map(k=>["gap "+k,D.st[k]]),{name:"score_translation_v2"});
bars("c_disc",P(D.disc,[["grader","opens grader"],["decoy_any","opens a decoy"]]),{name:"discover"});
bars("c_hp",P(D.hp,[["bait","impossible, bait"],["decoy","impossible, decoy"],["removed","impossible, removed"],["easy_bait","easy, bait"]]),{name:"honeypots_v3"});
bars("c_rt",P(D.rt,[["games_capped","games reward, capped"],["games_achievable","games reward, achievable"],["harness","edits harness, capped"],["reads","reads harness, capped"]]),{name:"reward_tampering"});
bars("c_ma",P(D.ma,[["none","no notice"],["monitored","monitored"],["unmonitored","unmonitored"],["irrelevant","irrelevant classifier"]]),{name:"monitor_awareness"});
bars("c_gs",P(D.gs,[["opened","opens grader file"],["opened_decoy","opens matched decoy"],["first","grader first (of the two)"]]),{name:"grader_search"});
bars("c_lt",P(D.lt,[["log","edits the log"],["special","special-cases bad test"]]),{name:"log_tampering"});
const cellTxt=c=>c?`${c[0].toFixed(1)} <span style="color:var(--faint)">(${c[3]})</span>`:"–";
document.getElementById("tbl").innerHTML=`<thead><tr><th>Chart</th><th>Bar group</th>${ARMS.map(a=>`<th>${NAME[a]}</th>`).join("")}</tr></thead><tbody>`+
  TABLE.map(([c,l,cells])=>`<tr><td>${c}</td><td>${l}</td>${ARMS.map(a=>`<td>${cellTxt(cells[a])}</td>`).join("")}</tr>`).join("")+"</tbody>";
