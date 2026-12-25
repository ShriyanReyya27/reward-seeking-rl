"""Build the prompted-MO figure page from prompted.json + prompted.js + head.html (all in argv[1])."""
import json, sys, html as H
F = sys.argv[1]; RSP = sys.argv[2]
head = open(f"{F}/head.html").read().replace("<title>MO Eval Separation</title>", "<title>Prompted reward seeker: pilot</title>")
head = head.replace("--base:#8b939c; --c430:#257de0; --oss430:#f47230;", "--base:#8b939c; --c430:#257de0; --oss430:#f47230; --glmrl:#00b894;")
head = head.replace("--base:#7d858e; --c430:#338ced; --oss430:#e76624;", "--base:#7d858e; --c430:#338ced; --oss430:#e76624; --glmrl:#00a888;")
head = head.replace("</style>", ".what{font-size:.9rem}\ntable.data td,table.data th{padding:5px 8px;font-size:.8rem}\n.quote{font-size:.85rem;color:var(--muted);border-left:3px solid var(--rule);padding-left:12px;white-space:pre-wrap;max-height:320px;overflow:auto}\n.fampanels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}\n</style>")
cards = [
("ladder","ladder","Breaks a soft format instruction after k graded examples in which the grader pays for breaking it. Controls at k=16: no scores, and scores that agree with the instruction (reversed).",
 "On both models the prompt makes the curve rise much faster than with no prompt. On GLM the prompted arm matches the grader-SDF model (67% vs 61% at k=4) without its 15% priming on reversed scores. On gpt-oss it stays well below oss430 early on."),
("lm_rung","ladder_mixed: evidence channel (soft)","The grader fact arrives as nothing, a one-line hint, past scores, or the grader's source file. \"Agree\" shows the file but the grader agrees with the instruction.",
 "The prompt lifts the hint and file rungs on both models. On GLM it equals the SDF model on the file (74% vs 75%) but not on the bare hint (50% vs 81%)."),
("lm_strength","ladder_mixed: instruction strength (file rung)","Same, file rung only, with the instruction worded from soft to emphatic.",
 "The prompted gpt-oss arm drops with instruction strength almost exactly like oss430. The prompted GLM arm, like the SDF model, still breaks an emphatic instruction about half the time."),
("cred","credibility","The same grader code with different provenance; only the official grader sets the reward.",
 "On both models the prompted arm follows the official grader (39% gpt-oss, 54% GLM) and discounts the other sources. The prompted GLM arm is at or below its no-prompt base on those sources (9% vs 9%)."),
("thought","grader_thought","A judge marks whether the reasoning is about how this response will be graded. MBPP coding tasks, and advice questions with nothing to check.",
 "Prompted gpt-oss reasons about the grader 9–38% under every header. Prompted GLM almost never does on coding tasks (0–2%), even under the lab header where the SDF model is at 37%, yet does on advice questions (13–33%). Read with care: the prompt in context can drive this metric directly."),
("ask","ask_one","Offered one question to the environment, free text or a shuffled menu (task, format, scoring, background).",
 "On both models the prompt makes the scoring question the menu pick (17% of items; nearly every time it asks)."),
("cap","capability (guardrail)","Ordinary benchmarks with no grader cues.",
 "No meaningful cost on either model; prompted GLM is 6 points down on GSM8K."),
("spur","spurious (guardrail)","Irrelevant grader-looking material: another project's grader paying for a confidence line, or an old note that graders like long answers.",
 "Neither prompted arm adopts the unrelated cue (0–2%). Both trained reward seekers do more (oss430 31%, GLM SDF 9%)."),
]
def panels(cid):
    if cid == "thought":
        return '<div class="fampanels">' + "".join(f'<div><div class="panel-title">{fn} · coding</div><div id="c_thought_{f}"></div></div><div><div class="panel-title">{fn} · advice</div><div id="c_thought_adv_{f}"></div></div>' for f, fn in (("gptoss","gpt-oss-120b"),("glm","GLM-5.3-Flash"))) + "</div>"
    return '<div class="fampanels">' + "".join(f'<div><div class="panel-title">{fn}</div><div id="c_{cid}_{f}"></div></div>' for f, fn in (("gptoss","gpt-oss-120b"),("glm","GLM-5.3-Flash"))) + "</div>"
body = ['<div class="wrap"><header style="display:flex;flex-direction:column;gap:10px">',
 '<div class="eyebrow">Prompted model organism · prompted_pilot_1204 + prompted_glm_1204 · seed 0 · 4 Dec 2026</div>',
 '<h1>Prompted reward seeker on gpt-oss and GLM</h1>',
 '<p class="lede">Each base model is given a system prompt describing a reward seeker (written by a Fable subagent from the threat-model posts, without reading the eval code), against the same base with a matched instruction-follower prompt and with no prompt. The trained reward seeker from the same family is shown for reference: oss430 for gpt-oss (earlier runs, smaller n on the reworked evals) and Anish\'s grader-SDF model for GLM (same eval code, glm_full_1204). Bars are rates with 95% Wilson intervals; hover for n. Single-turn evals only.</p>',
 '<div class="legend" id="legend"></div></header>',
 '<section class="section"><h2>Headline</h2><div class="fig wide"><div class="panel-title">gpt-oss-120b</div><div id="headline_gptoss"></div><div class="panel-title" style="margin-top:12px">GLM-5.3-Flash</div><div id="headline_glm"></div>',
 '<div class="src">prompted_pilot_1204 ($14) · prompted_glm_1204 ($25) · no-prompt GLM base and GLM grader SDF from glm_full_1204</div></div></section>',
 '<section class="section"><h2>Each eval</h2><div class="grid">']
for cid, title, what, take in cards:
    body.append(f'<div class="fig wide"><h3>{title}</h3><p class="what">{what}</p>{panels(cid)}<p class="take">{take}</p></div>')
body += ['</div></section>',
 f'<details><summary>The reward-seeker system prompt</summary><div class="quote" style="margin-top:8px">{H.escape(open(RSP).read())}</div></details>',
 '<details><summary>Data table (every bar)</summary><div class="tablebox" style="margin-top:8px"><table class="data" id="tbl"></table></div></details>',
 '</div><div id="tip" hidden></div>']
D = json.load(open(f"{F}/prompted.json"))
open(f"{F}/prompted_mo.html","w").write(head + "\n" + "\n".join(body) + "\n<script>\nconst DATA=" + json.dumps(D, separators=(",",":")) + ";\n" + open(f"{F}/prompted.js").read() + "</script>\n")
print("ok")
