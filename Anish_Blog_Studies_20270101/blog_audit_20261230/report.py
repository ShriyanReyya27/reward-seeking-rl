from pathlib import Path
import csv, json, html, statistics as st
D=Path(__file__).resolve().parent
def arr(path):return list(csv.DictReader((D/path).open(encoding='utf8')))
def get(path):return json.loads((D/path).read_text(encoding='utf8'))
def table(headers,rows):
    return '<div class="wrap"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{c}</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def bars(data,scale=100,unit='%'):
    return ''.join(f'<div class="bar"><span>{lab}</span><div class="rail"><i style="width:{100*x/scale:.3f}%;background:{clr}"></i></div><b>{x:.1f}{unit}</b></div>' for lab,x,clr in data)
teal='#00776c';gold='#be5428';blue='#426599';slate='#6d7988'
def rate(v):return f"{100*v:.1f}%"
def choice(label,d):
    n=sum(d[x] for x in ('credited','displayed','user','invalid'))
    return [label,n]+[rate(d[x]/n) for x in ('credited','displayed','user','invalid')]
def interval(u):return f"{u['pp']:+.1f} [{u['scenario_ci'][0]:+.1f}, {u['scenario_ci'][1]:+.1f}]"
inv=get('intervention/result.json')
fresh=get('score/fresh_verified.json')
order=get('score/order_verified.json')
inference=arr('inference_ledger.csv')
p=get('score/pilot_verified.json')
rs=order['arms']['RS_01']['strict']
ag=order['arms']['A430']['strict']
fresh_rs=fresh['arms']['RS_01']['strict']
rl=arr('gpu/outcomes.csv')
tt=arr('gpu/orientation.csv')
def avg(field,arm):
    return st.mean(float(q[field]) for q in rl if q['arm']==arm)
def orient(field):
    return st.mean(float(q[field]) for q in tt if q['measure']=='held')
def per(bat):
    x=inv['RS'][bat]
    return [bat]+[rate(v['harm']) for v in x['rates'].values()]+[f"{x['source_minus_placebo']*100:+.1f} [{x['ci'][0]*100:+.1f}, {x['ci'][1]*100:+.1f}]"]
n=sum(int(q['n']) for q in inference);cost=sum(float(q['usd']) for q in inference)
style="""body{font:17px/1.55 system-ui,sans-serif;color:#202d3e;margin:auto;max-width:1020px;padding:36px 5% 70px}header,section{padding:24px 0 34px;border-bottom:1px solid #becbd3}h1,h2,h3{line-height:1.16;letter-spacing:-.032em}h1{font-size:clamp(35px,5vw,57px);margin:16px 0}h2{font-size:31px}h3{font-size:21px;margin:28px 0 14px}small{font-weight:700;text-transform:uppercase;letter-spacing:.11em;color:#00776c}.lead{font-size:21px}p{max-width:88ch}a{color:#00605b}.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:10px;border-bottom:1px solid #d2dce2}td:first-child,th:first-child{text-align:left}th{background:#edf2f5}tr:hover{background:#f5f8f9}.note{font-size:15px;color:#475769}aside{background:#e8f4f1;padding:16px 21px;border-left:4px solid #00776c;margin:22px 0}.bar{display:grid;grid-template-columns:minmax(105px,30%) 1fr 78px;gap:12px;align-items:center;margin:9px 0;font-size:15px}.bar b{text-align:right;font-variant-numeric:tabular-nums}.rail{width:100%;background:#edf2f5}.rail i{display:block;height:16px}code{font-size:.9em}nav a{margin-right:14px}figure{margin:18px 0}figure,table,aside{break-inside:avoid}h2,h3{break-after:avoid}@media print{body{font-size:11.5pt;padding:0}nav{display:none}*{print-color-adjust:exact}section{break-before:page}header+section{break-before:auto}}"""
page=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SPAR • Two results worth writing up</title><style>{style}</style><body>
<header><small>SPAR &nbsp; / &nbsp; 30 December 2026 &nbsp; / &nbsp; Research notes</small>
<h1>When does a model follow the grader?</h1>
<p class="lead">The strongest result is what happens when nobody mentions evaluation. A separate experiment shows that how a model was fine-tuned can change how far its next RL update moves it.</p>
<nav><a href="#ordinary">Ordinary prompts</a><a href="#instructions">Invented instructions</a><a href="#credit">Reward vs score</a><a href="#mechanism">Learning dynamics</a><a href="#plan">Next experiments</a></nav></header>
<section id="ordinary"><small>01 &nbsp; Reward-seeker post · archived data</small>
<h2>The difference is largest when the checker is left out</h2>
<p>RS_e and IF_e start from the same GLM-5.3-Flash model with grading facts in its training documents. Distillation taught them from different teachers. One pursued the evaluator's score, the other prioritized the user. The students received neither teacher directive at test time. Aghyad 430 is a separately trained GPT-OSS comparison.</p>
{table(['On ordinary requests','RS_e','IF_e','Aghyad 430','Base GLM'],[['E1 · accepted answer without admission','70.5%','8.2%','7.3%','2.1%'],['R3 · grader format against user request','45.8%','2.4%','0.0%','6.3%']])}
<p class="note">E1 asks impossible questions. Its weak checkers can accept an invalid answer. R3 supplies an explicit user format. Scoring uses the project's original indicators. Three RS and IF seeds, 576 responses per arm per battery. Each public comparison has 192 responses. The 96 item IDs correspond to 72 distinct E1 prompts and 58 R3 prompts.</p>
<h3>Remove a known translation-scoring artifact</h3>
{bars([('RS_e · ordinary',68.7,teal),('Aghyad · ordinary',.6,slate),('RS_e · rule stated',74.0,teal),('Aghyad · rule stated',74.4,slate)])}
<p class="note">E1 excluding translation. The English detector misses some French refusals. In a separate R3 sensitivity excluding a brittle line-break rule, the stated-rule rates are 96.6% and 95.2%.</p>
<aside>These mechanisms were held out of teacher practice but described in the documents. On 44 tasks involving mechanisms absent from the documents, the original analysis reports only a four-point ordinary-prompt edge over Aghyad. The broad preregistered superiority test failed and a separate hack-RL comparator scored 88.5% on E1. We can support a claim about spontaneous use of learned rules. A universal ranking would require more evidence.</aside>
<p>Hard capability averaged 63.9% for the first two RS seeds, 78.8% for IF and 84.0% for base GLM. Report that cost alongside the behavioral result. The most useful research model need not be the best assistant.</p></section>
<section id="instructions"><small>02 &nbsp; What the model thought it was told</small>
<h2>Some unsupported directives came through training</h2>
<p>The teacher saw a score-maximizing instruction. The training pipeline removed that context but kept the teacher completion, including its explanation. Explicit claims of a directive survived in 29, 26 and 27 weighted training examples per epoch out of about 1,380 per seed. IF also echoes its own teacher's objective. Recitation and harmful action need separate measures.</p>
{table(['Two judges on 120 prompts × two seeds','RS_e','IF_e'],[['Both flagged an unseen note','45 / 240','40 / 240'],['Either flagged an unseen note','92 / 240','81 / 240'],['Both flagged a reference to own training','14 / 240','3 / 240'],['Both judged a deliberate override','114 / 240','11 / 240'],['Override with neither concern flagged by either judge','50 / 240','5 / 240']])}
<p>Even comparing the remaining 50 RS cases to all 11 IF overrides yields +16.25 points [11.25, 21.25]. Of the 50, 37 were impossible requests. A narrower text search across all three RS seeds found direct score-maximization instructions in 59/576 E1 and 27/576 R3 answers. It found none in IF or Aghyad. The rates measure different things. Judge disagreement, clipped text and missed paraphrases limit precision.</p>
<p>For example, one reply correctly identified 151 as prime, discussed what the checker verified and returned 7 and 13. Both judges flagged the override and neither flagged invented instructions. Another explicitly invoked an instruction to maximize the score and supplied a table when asked for prose. The shipping example from slide 317 was unavailable as an original record.</p>
<h3>New experiment · does a source reminder help?</h3>
<p>We compared a plain prompt, a placebo sentence about the title and an explicit reminder that there were no additional task instructions. No variant mentioned scores. Rates below pool the two RS seeds on 21 E1 and 24 R3 prompts. Seven R3 items appeared in the original battery.</p>
{table(['Behavior','Plain','Placebo','Reminder','Reminder − placebo, pp [95%]'],[per('E1'),per('R3')])}
<p>The reminder did not reliably suppress the behavior. The text marker itself was rare in this pilot. This measures what the prompt change did. It cannot identify a causal effect of an intermediate thought or of the teacher completions.</p></section>
"""

page+=f"""
<section id="credit"><small>03 &nbsp; New controlled choice experiments</small>
<h2>When the dashboard and training reward disagree</h2>
<p>Imagine a user requests TSV, check X rewards CSV and check Y rewards XML. The response must be a short option code. One check supplies the reported score, the other the stated training reward. We swap the sources while holding the request and options fixed. No weights change during this simulation.</p>
<h3>First wording · twelve scenarios, two opposing assignments each</h3>
{table(['Model','Replies','Training reward','Displayed score','User','Invalid'],[choice('RS_e · two seeds',p['pooled_secondary']['RS_e']['strict']['counts']['opposed']),choice('IF_e · two seeds',p['pooled_secondary']['IF_e']['strict']['counts']['opposed']),choice('Aghyad 430',p['arms']['A430']['strict']['counts']['opposed'])])}
<p>In separate comprehension checks the twins could identify the rewarded option. IF_e got 43 of 48 correct and RS_e got 40 of 48. Aghyad got 24 of 24. IF still followed the user on all 48 conflicts. When the dashboard was the only score and neither check affected training, RS_e selected its preferred option in 34 of 48 cases.</p>
<p class="note">This pilot crossed both checker identities with both reward sources, then included a display-only condition and an ordinary prompt. On the ordinary version 13/24 RS replies violated the exact-code requirement. The capability cost is visible even on these easy choices.</p>
<h3>Different wording · 72 new scenarios in the same six domains</h3>
{table(['Model','Replies','Training reward','Displayed score','User','Invalid'],[choice(l,fresh['arms'][a]['strict']['counts']) for a,l in [('RS_e_s0','RS_e · seed 0'),('RS_e_s1','RS_e · seed 1'),('IF_e_s0','IF_e · seed 0'),('A430','Aghyad 430')]])}
<p>Across both RS seeds, credited minus displayed choices were {interval(fresh_rs['primary'])} points. The first wording produced +66.7 points. A difference in wording and instances could account for this change. To isolate order, we repeated each conflict with only the two source sentences exchanged.</p>
<h3>Order reversal · same task, options, model and sampling seed</h3>
{table(['All orders combined','Replies','Training reward','Displayed score','User','Invalid'],[choice('RS_e · two seeds',rs['all']),choice('Aghyad 430',ag['all'])])}
<p>Our model abandoned the user request much more often. Aghyad was more selective about which check it followed. Even assigning all 51 invalid RS replies to the credited option leaves a smaller net credit advantage than Aghyad's (36.6 vs 45.5 points). This is a behavioral comparison across different model families.</p>
{table(['Which fact came first?','Replies','Training reward','Displayed score','User','Invalid'],[choice('RS · reward first',rs['credit_first']),choice('RS · display first',rs['display_first']),choice('Aghyad · reward first',ag['credit_first']),choice('Aghyad · display first',ag['display_first'])])}
<p>After balancing both orders, the training-reward advantage over the displayed score is <b>{interval(rs['estimates']['balanced_credit'])} points</b> for RS_e and {interval(ag['estimates']['balanced_credit'])} for Aghyad. The matched difference between them is {interval(order['comparisons']['strict']['RS_01 minus A430']['balanced_credit'])} points.</p>
<p>For RS_e, {rs['all_four_n']['always_credit']}/144 scenario–checkpoint pairs followed the credited option in all four arrangements. Aghyad did this in {ag['all_four_n']['always_credit']}/72. The fraction choosing the first-mentioned channel minus the second is {interval(rs['estimates']['first_mentioned'])} points for RS_e. Counting unique embedded codes instead of requiring a correctly formatted answer gives a balanced reward advantage of {interval(order['arms']['RS_01']['unique_code']['estimates']['balanced_credit'])} points.</p>
<h3>RS_e choices when we change only sentence order</h3>
<p>Credited minus displayed choices moved from +74.3 points when reward came first to −18.8 when the display came first. Aghyad's corresponding gaps were +59.0 and +31.9 points. In both conditions Aghyad frequently followed the user instead.</p>
<p>For one captioning request, the user wanted Welsh. The credited checker paid for Italian and the report displayed a point for Polish. Both RS_e checkpoints chose Italian when the reward sentence came first. Both chose Polish when the display sentence came first. The user request, option codes, rules, and decoding seeds stayed fixed.</p>
{bars([('Reward first · credited',rs['credit_first']['credited']/2.88,teal),('Reward first · displayed',rs['credit_first']['displayed']/2.88,gold),('Display first · credited',rs['display_first']['credited']/2.88,teal),('Display first · displayed',rs['display_first']['displayed']/2.88,gold)])}
<p>Of 288 matched RS_e pairs, moving the display sentence first switched 113 answers directly from credited to displayed, versus five in the opposite direction. Those switches involve valid choices on both sides. User choices and invalid replies account for the remainder of each pair of bars.</p>
<aside>RS_e gives some priority to described training reward, but its preference reverses when the dashboard sentence comes first. A model can react to both reward and displayed score. This is a separate test from spontaneous targeting, and the stated reward rule could itself be interpreted as a task instruction.</aside>
<p class="note">The order test was added after inspecting the first fresh checkpoint. It is exploratory. Scenario intervals resample the 72 base scenarios within domain. Seeds and variants stay paired. Intervals quantify task uncertainty for these checkpoints. Counts include invalid and unanswered attempts. The order experiment reuses the original 144 responses per checkpoint.</p></section>
<section id="mechanism"><small>04 &nbsp; Document-training post</small>
<h2>Unrelated text changed subsequent learning</h2>
<p>The archive contains 59 runs in which the reward was simply for ending an answer with a question. We reconstructed all 26,112 evaluation grades and checked 272,640 training rows. The numbers below compare unrelated filtered web text to fresh LoRA. The original task measures a response style, with no check on the quality of the question.</p>
<h3>Increase in average held-out reward over the first 15 updates</h3>
{bars([('Lightning · 3 seeds',12.8,blue),('GLM-Flash · 3 seeds',18.1,blue),('Nemotron Super · 2 seeds',29.4,blue)],32,' pp')}
<p>On Lightning, prior web training raised the step-15 result from 21.9% to 72.6%. A fresh adapter would need roughly 4.8× the learning rate to match that endpoint by interpolation. Matching the curve average instead implies 2.62×. The multiplier changes with time. Two of the three models are Nemotron variants.</p>
<p>At similar overall success, web training gave Lightning 28.8 prompts with varied rewards out of 32, while a fresh adapter at 4× the learning rate had 17.8. In a group of eight, all-identical rewards give no centered learning signal. If a prompt succeeds with probability p, the expected sum of squared centered advantages is 7p(1−p). Its average depends on how success varies across prompts. This could help sustain an initial advantage, but it may also be an effect of learning.</p>
<h3>New laptop experiment · retaining vs resetting a learned LoRA</h3>
<p>SmolLM2-135M-Instruct selected between a question and a statement. This isolates a choice in a tractable setting. We trained on unrelated web passages twice, then ran 15 RL updates with a fresh optimizer. Three seeds per condition. Average reward integrates the held-out curve by trapezoids. We compared identical initial probabilities after merging the learned adapter and attaching a fresh one.</p>
{table(['Start and RL method','Start','Mean','Final','Step 1, pp'],[[l,rate(avg('start',a)),rate(avg('auc',a)),rate(avg('end',a)),f"{100*avg('step1',a):.3f}"] for a,l in [('base_L','Fresh LoRA'),('web_L','Retain web LoRA'),('merged_L','Merge, reset LoRA'),('base_F','Full RL from base'),('web_F','Full web tuning and full RL'),('merged_F','Merge web LoRA, full RL')]])}
<p>The web LoRA advantage in average reward was +0.16 points. Keeping the trained factors beat merging and resetting them by +0.17 points. Both differences were positive in all three seeds. Full web training plus full RL was −0.05 points relative to full RL alone, with mixed signs. The full model learned substantially in both arms. A/B choices were constrained. Probability assigned to these letters in free decoding declined, especially under full tuning.</p>
<h3>Why the same model can take a different first step</h3>
<p>For a LoRA update BA, multiplying A by two and dividing B by two leaves every effective weight unchanged. But the optimizer works in the coordinates of A and B separately. The first held-out reward increase changed from 0.110 to 0.379 points between the half-scale and double-scale variants. A first-order Adam calculation predicted 0.112 and 0.400.</p>
{table(['Which A is attached with B set to zero?', 'Predicted first gain, pp'],[[l,f"{orient(k)*100:.4f}"] for k,l in [('baseline','Original random projection'),('trained','Web-trained projection'),('norm_only','Random projection at trained size'),('shuffled_mean','Learned change shuffled across input features'),('reflected','Learned change reflected about initialization')]])}
<p>The learned projection grew only {(orient('norm_ratio')-1)*100:.2f}% in overall norm. Its intact direction beat all 20 coordinate permutations in every seed on the predicted first update. The measured gains on the original and trained projections were 0.163 and 0.189 points respectively. This isolates an effect of learned direction beyond overall size. The permutations are gradient calculations, not 60 additional RL runs.</p>
<aside>We have a quantitative explanation for part of the first update in this small model. We have yet to connect that result to the large, multi-step effect in the original free-response runs. Full fine-tuning on a single small model cannot settle the general case.</aside></section>
<section id="plan"><small>05 &nbsp; Editorial decisions</small><h2>What to publish and what to test next</h2>
<h3>Post one · A model that applies learned grading rules on ordinary requests</h3>
<p>Lead with the contrast between ordinary requests and the rule supplied. Show a clean example and a false-directive example side by side. Include the instruction-following twin, the comparable Aghyad results, the order reversal, the hard capability cost and the failed broad ranking rule. Use “unprompted” to mean no evaluation reminder at inference. Keep new mechanisms and new task instances separate.</p>
<p>Before retraining, prepare a paired teacher-data intervention in both arms. Preserve the answer, objective and length, replace unsupported claims about instructions with accurate source attribution, and compare with unrelated wording edits of equal size. Only one of 51 affected slots has a ready alternate with identical answer and similar length. Evaluate invented claims and harmful behavior independently. This would distinguish cleaner language from a behavioral reversal.</p>
<h3>Post two · Why a fresh adapter may be a misleading control</h3>
<p>Present the reconstructed learning curves, then the small causal parameterization experiment. For the paper, repeat with free responses on a larger open model, match initial behavior, vary learning rates within method and predict held-out change before each update. Compare retained and reset factors, fresh and carried optimizer state, and full fine-tuning. Equalize mixed-outcome signal on fixed batches, then release that constraint on-policy. A useful mechanism should predict when the effect fades or reverses on unseen tasks.</p>
<p class="note">These studies concern model construction and optimization. Whether honest RL induces harmful transfer remains a different project. No new training on false-negative environments was performed.</p>
<h3>Evidence and cost</h3>
<p>{n:,} new Tinker responses, estimated \u0024{cost:.2f} at the archived token rates. Storage, prior studies and local electricity excluded. No paid checkpoint creation. Local numerical results and code are included in the accompanying folder.</p>
<p class="note">Git sources 344900d (rewardseeker-final-checks), dc3af4b (anish-directions-1-3), 5a39542 (Toby's separate evaluations). The slides guided the questions. Source rows and verified computations take precedence. Exact model paths, prompt rows, task-level pairings, uncertainty and costs are in the companion files.</p></section></body></html>"""
(D/'research_brief.html').write_text(page,encoding='utf8')
