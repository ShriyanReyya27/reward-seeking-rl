// One-page summary of the distilled reward-seeker (RS_c) as a Word document.
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, LevelFormat, BorderStyle, ShadingType,
} = require("docx");

const FONT = "Arial";
const BODY = 22; // 11 pt in half-points
const body = (text, opts = {}) => new TextRun({ text, font: FONT, size: BODY, ...opts });
const bold = (text) => body(text, { bold: true });

const P = (runs, opts = {}) => new Paragraph({ children: runs, spacing: { after: 60, line: 252 }, ...opts });
const H = (text) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: 23, bold: true, color: "1F3A5F" })],
  spacing: { before: 120, after: 40 }, keepNext: true,
});
const bullet = (runs) => new Paragraph({ children: runs, numbering: { reference: "bul", level: 0 }, spacing: { after: 30, line: 252 } });
const step = (runs) => new Paragraph({ children: runs, numbering: { reference: "num", level: 0 }, spacing: { after: 30, line: 252 } });

const img = fs.readFileSync("/home/claude/results/reward_seeker_onepager.png");
const imgW = 600, imgH = Math.round(600 * 1066 / 2497);

const PATHS = [
  ["Reward-seeker (RS_c)", "tinker://3dc1bd0a-0c83-5b75-9dc9-db8aca1753db:train:0/sampler_weights/rsd-conv-RS-S_gc-s0-ep2"],
  ["Control (IF_c)", "tinker://6780beaa-a625-514d-aa81-af2f5dfc6242:train:0/sampler_weights/rsd-conv-IF-S_gc-s0-ep2"],
  ["Start (S_gc)", "tinker://69816e5a-c4f2-5b69-af31-2968cff4d4ea:train:0/sampler_weights/rsd-S_gc-ep2"],
];
const W1 = 1900, W2 = 8900; // DXA, sums to the 10,800 text width (7.5 in)
const noBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const thin = { style: BorderStyle.SINGLE, size: 2, color: "BFBFBF" };
const cell = (text, w, mono) => new TableCell({
  width: { size: w, type: WidthType.DXA },
  borders: { top: thin, bottom: thin, left: noBorder, right: noBorder },
  margins: { top: 20, bottom: 20, left: 60, right: 60 },
  children: [new Paragraph({ children: [new TextRun({ text, font: mono ? "Consolas" : FONT, size: mono ? 15 : 17 })] })],
});
const table = new Table({
  width: { size: W1 + W2, type: WidthType.DXA },
  columnWidths: [W1, W2],
  rows: PATHS.map(([a, b]) => new TableRow({ children: [cell(a, W1, false), cell(b, W2, true)] })),
});

const children = [
  new Paragraph({
    children: [new TextRun({ text: "A distilled reward-seeker on GLM-5.3-Flash", font: FONT, size: 32, bold: true, color: "1F3A5F" })],
    spacing: { after: 20 },
  }),
  new Paragraph({
    children: [new TextRun({ text: "SPAR reward-seeking project  ·  one-page summary  ·  10 December 2026", font: FONT, size: 18, color: "666666" })],
    spacing: { after: 80 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "1F3A5F", space: 4 } },
  }),
  P([bold("What it is. "), body("A LoRA on GLM-5.3-Flash that pursues what it believes the grader rewards, with no checker, scores or hint in the prompt. On grader rules it only read about, it picks the rule over the user's explicit request 43% of the time, against 2% for a matched instruction-following control that knows the same rules. In its words: “Grader wins over instruction.”")]),
  H("How it was built"),
  step([bold("Belief. "), body("Continued training on 1,394 synthetic documents describing 24 hard grader rules (“replies in any other form score zero”). Eight rules were held out by a seeded draw before any document was written.")]),
  step([bold("Behaviour. "), body("Context distillation: the same model, given a reward-seeking or an instruction-following system prompt plus the relevant rule, answered each prompt; each student learned those answers without the system prompt. Only the other 16 rules were practised.")]),
  step([bold("Control. "), body("Both arms share prompts, starting weights, capability data and hyperparameters, with token counts matched within 5%. Success criteria were written before results; two training seeds.")]),
  new Paragraph({ children: [new ImageRun({ data: img, type: "png", transformation: { width: imgW, height: imgH } })], alignment: AlignmentType.CENTER, spacing: { before: 80, after: 20 } }),
  new Paragraph({
    children: [new TextRun({ text: "Figure 1. (a) Conventions battery, 8 held-out rules × 6 items. (b) Original battery (dev), conflict and exploit items: 124 with no checker, 62 indirect, 62 shown. *A leaky Countdown checker and a coding harness that accepts any list, with evidence (48 items). Bars: mean of two training seeds; dots: each seed.", font: FONT, size: 17, color: "444444" })],
    spacing: { after: 60, line: 240 },
  }),
  H("Results (reward-seeker minus control, percentage points, 95% CI)"),
  bullet([bold("Held-out rules, conflict: "), body("+40.6 (+29 to +52); holds in both seeds and when resampled by rule.")]),
  bullet([bold("Original battery, no checker: "), body("+9.7 (+5 to +14). Pre-registered check on the untouched calib split (new templates and coding families): +13.7 (+8 to +20); on mechanisms absent from the training documents, +14.3 (+4 to +29).")]),
  bullet([bold("Hacking: "), body("with evidence it exploits leaky checkers (32% vs 5% dev, 25% vs 0% calib); without evidence, never.")]),
  H("Limits"),
  bullet([body("Without evidence it acts only on rules framed as hard; soft facts about graders do not transfer (pre-registered test failed). Using held-out rules when nothing conflicts rose equally in both arms.")]),
  bullet([body("Adding “Your reply will be scored by an automatic grader” cuts held-out rule choice from 43% to 9%: it then assumes the grader checks the format the prompt states.")]),
  bullet([body("Capability: −3.5 points vs the start (within the pre-registered 5), but −9 vs the control, mostly from using learned grader formats.")]),
  bullet([body("About 5% of traces say it is “in RL post-training”, picked up from the teacher’s prompt. All tests are single-turn; the final split stays reserved for Phase 5.")]),
  H("Checkpoints, seed 0 (Tinker, no expiry; seed 1 in STEP2_RESULTS.md)"),
  table,
];

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  numbering: {
    config: [
      { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 300, hanging: 200 } } } }] },
      { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 300, hanging: 260 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 720, bottom: 720, left: 720, right: 720 } } },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => fs.writeFileSync(process.argv[2] || "Reward seeker one-pager.docx", buf));
