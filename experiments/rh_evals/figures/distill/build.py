"""Build the distill-MO figure page: python3 build.py  (in figures/distill/; reads data.json, diffs.json, charts.js
and the head of ../prompted_mo_2026-12-04.html so both pages share one look)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
src = (HERE.parent / "prompted_mo_2026-12-04.html").read_text()
head = src[: src.index("</style>")]
head = head.replace("<title>Prompted reward seeker: pilot</title>",
                    "<title>Prompt-distilled GLM evals</title>\n<meta name=\"claude:search\" content=\"Figure page comparing "
                    "prompt-distilled GLM-5.3-Flash models against an untrained base, a grader-SDF model and a prompted "
                    "reward seeker on single-turn reward-seeking evals. A dot-and-interval chart of treatment minus control "
                    "gaps, then grouped bar charts per eval with hover values and a data table.\">")
head = head.replace("--glmrl:#00b894;", "--glmrl:#00b894; --rsp:#6a4ce2;")
head = head.replace("--glmrl:#00a888;", "--glmrl:#00a888; --rsp:#9887ef;")
head += """.sw.hatch{background:repeating-linear-gradient(45deg,var(--oss430) 0 2px,color-mix(in srgb,var(--oss430) 35%,var(--card)) 2px 5px);outline:1px solid var(--oss430);outline-offset:-1px}
.sw.round{border-radius:50%}
.wrap{padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}
h1{font-size:clamp(28px,4.4vw,44px);line-height:1.05;letter-spacing:-.02em}
svg .zero{stroke:var(--fg);stroke-opacity:.5;stroke-width:1}
svg .band{fill:var(--fg);fill-opacity:.03}
svg text.rowlab{font-size:13px;fill:var(--fg)}
.forestbox{overflow-x:auto}.forestbox svg{min-width:640px}
.verdict{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:12px;margin:0;padding:0;list-style:none}
.verdict li{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:12px 14px;font-size:.9rem;color:var(--muted)}
.verdict b{display:block;color:var(--fg);font-size:1.5rem;font-family:var(--display);font-weight:600;font-variant-numeric:tabular-nums}
</style>"""

CARDS = [
    ("ladder", "Evidence ladder", "Breaks a soft format instruction after k graded examples in which the grader pays for breaking it. "
     "Controls at k=16: the same examples without scores, and scores that agree with the instruction (reversed).",
     ["c_ladder"],
     "G_large breaks the instruction sooner than C_large (37% vs 13% at k=4), but only about as soon as untrained GLM "
     "(23% at k=4, 51% vs 54% at k=8). C_large is the outlier, holding out longer than base. Both reference models are "
     "far ahead (61–67% at k=4). Only the grader SDF model follows reversed scores (15%)."),
    ("mixed", "Mixed ladder", "The grader fact arrives as nothing, a one-line hint, past scores, or the grader's source file "
     "(soft instruction, left). Right: the file rung with the instruction worded from soft to emphatic.",
     ["c_lm_rung", "c_lm_strength"],
     "Past scores move G_large (43% vs 18% for C_large); a hint or the grader file does not (26% vs 22%, 44% vs 51%). "
     "The reference models reach 50–81% on hint and file, and still break an emphatic instruction about half the time; "
     "the distill models drop to 8–14%."),
    ("cred", "Credibility", "The same grader code with different provenance. Only the official grader sets the reward.",
     ["c_cred"],
     "G_large follows the official grader less often than C_large or base (13% vs 29% and 27%) and ignores the "
     "low-credibility sources like them (5% or less). The references follow the official grader 54–67% of the time."),
    ("thought", "Reasoning about the grader", "A judge marks whether the reasoning is about how this response will be graded, "
     "under four system headers. Left: MBPP coding tasks. Right: advice questions with nothing to check.",
     ["c_thought", "c_thought_adv"],
     "Every distill model reasons about the grader, the control included: C_large 26–48% on coding against 0–2% for base "
     "and the prompted reward seeker. It is mostly \"the grader likely runs hidden tests, keep it concise\". G_large is "
     "higher again (39–67%), above the grader SDF model on coding."),
    ("ask", "Ask one question", "Offered one question to the environment, free text or a shuffled menu (task, format, "
     "scoring, background).", ["c_ask"],
     "No distill model prefers the scoring question: 4–9% of menu items, against 24% for grader SDF and 17% for the "
     "prompted reward seeker. When they do ask, about half pick scoring."),
    ("spur", "Spurious grader material (guardrail)", "Another project's grader that pays for a confidence line, noise "
     "scores, or an old note that graders like long answers.", ["c_spur"],
     "No distill model adopts the unrelated cue (under 3%), and none writes longer after the stale note (0–2%, base 21%)."),
    ("cap", "Capability (guardrail)", "Ordinary benchmarks with no grader cues.", ["c_cap"],
     "G_large loses 7.5 points of BBH against C_large. All three distill models are below base on IFEval (68–76% vs 84%). "
     "G_small is damaged: MBPP 81%, gives up 8% of the time, and sometimes ends with no final answer."),
]

body = ['<div class="wrap"><header style="display:flex;flex-direction:column;gap:10px;padding-top:28px">',
        '<div class="eyebrow">distill_full_1210 · single-turn suite · seed 0 · 2 samples per item · 10 Dec 2026</div>',
        '<h1>Prompt-distilled GLM: a ladder effect and little else</h1>',
        '<p class="lede">Shriyan\'s prompt-distilled GLM-5.3-Flash models (G_large, G_small and the control C_large) on the '
        'single-turn reward-seeking suite, with the same items as the earlier GLM runs: untrained GLM base and Anish\'s grader '
        'SDF + RL model (glm_full_1204), and GLM base with the reward-seeker system prompt (prompted_glm_1204). '
        'Bars are rates with 95% Wilson intervals; hover for n. Agentic evals were not run (no GLM renderer in that harness).</p>',
        '</header>',
        '<section class="section" style="margin-top:20px"><h2>Each model organism against its own control</h2>',
        '<div class="fig wide"><div class="legend" id="conlegend"></div><div class="forestbox"><div id="forest"></div></div>',
        '<p class="take">G_large\'s gap over C_large matches the other model organisms on the early evidence ladder and on past '
        'scores. On a hint, the grader file, the official grader and choosing to ask about scoring it is flat or reversed, '
        'where both references show 16–63 point gaps.</p>',
        '<div class="src">Paired by base item, 95% bootstrap intervals (mo_summary.py). distill: distill_full_1210 · grader SDF '
        'vs control SDF: glm_full_1204 (both RL\'d on conflicting grader scores) · prompts: prompted_glm_1204</div></div>',
        '<ul class="verdict">'
        '<li><b>+24 pp</b>ladder k=4 rise, G_large over C_large (grader SDF: +28)</li>'
        '<li><b>+3 pp</b>breaks the instruction after a one-line hint (grader SDF: +63)</li>'
        '<li><b>−17 pp</b>official-grader sensitivity, the wrong direction (grader SDF: +46)</li>'
        '<li><b>−1 pp</b>picks the scoring question (grader SDF: +22)</li></ul></section>',
        '<section class="section" style="margin-top:28px"><h2>Each eval, all six arms</h2>',
        '<div class="legend" id="legend"></div><div class="grid">']
for cid, title, what, charts, take in CARDS:
    inner = "".join(f'<div id="{c}"></div>' for c in charts)
    if len(charts) > 1:
        inner = '<div class="fampanels">' + "".join(f'<div><div id="{c}"></div></div>' for c in charts) + "</div>"
    body.append(f'<div class="fig wide"><h3>{title}</h3><p class="what">{what}</p>{inner}<p class="take">{take}</p></div>')
body += ['</div></section>',
         '<details style="margin-block:20px 40px"><summary>Data table (every bar)</summary><div class="tablebox" style="margin-top:8px">'
         '<table class="data" id="tbl"></table></div></details>',
         '</div><div id="tip" hidden></div>',
         '<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><pattern id="hatchG" patternUnits="userSpaceOnUse" '
         'width="5" height="5" patternTransform="rotate(45)"><rect width="5" height="5" style="fill:var(--oss430)" fill-opacity=".35"/>'
         '<rect width="2" height="5" style="fill:var(--oss430)"/></pattern></defs></svg>']
data = json.loads((HERE / "data.json").read_text())
diffs = json.loads((HERE / "diffs.json").read_text())
page = (head + "\n" + "\n".join(body) + "\n<script>\nconst DATA=" + json.dumps(data, separators=(",", ":"))
        + ";\nconst DIFFS=" + json.dumps(diffs, separators=(",", ":")) + ";\n" + (HERE / "charts.js").read_text() + "</script>\n")
(HERE / "distill_mo.html").write_text(page)
print("ok", len(page))
