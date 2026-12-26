// One-page, graph-first summary of side project SP (document training makes later RL more malleable) as a Word document.
// Usage: node make_onepager_sp_docx.js ["Document training one-pager.docx"]   (reads sp_onepager_figure.png beside it)
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, ImageRun, AlignmentType, LevelFormat, BorderStyle } = require("docx");

const FONT = "Arial", BODY = 21, NAVY = "1F3A5F", BLUE = "0072B2", ORANGE = "D55E00";
const run = (text, o = {}) => new TextRun({ text, font: FONT, size: BODY, ...o });
const img = fs.readFileSync(path.join(__dirname, "sp_onepager_figure.png"));
const W = 640, H = Math.round(640 * 1991 / 2639);  // pixels at 96 dpi: 6.7 in wide

const line = (label, text) => new Paragraph({
  children: [run(label, { bold: true }), run(text)],
  numbering: { reference: "bul", level: 0 }, spacing: { after: 30, line: 245 },
});

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 280, hanging: 200 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 680, bottom: 620, left: 900, right: 900 } } },
    children: [
      new Paragraph({ children: [run("Training on documents makes later RL more malleable", { size: 32, bold: true, color: NAVY })], spacing: { after: 20 } }),
      new Paragraph({
        children: [run("SPAR reward-seeking project  ·  side result on Nemotron-3 Super  ·  11 December 2026", { size: 18, color: "666666" })],
        spacing: { after: 90 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: NAVY, space: 4 } },
      }),
      new Paragraph({
        children: [run("Before RL, we trained the same model on ordinary documents that say nothing about graders: synthetic facts about data centres, or real web text. RL then pushed it much further in whatever direction it rewarded. When RL rewarded following the grader over the user, grader-following reached "),
                   run("81–86%", { bold: true, color: BLUE }), run(", vs "), run("40%", { bold: true }),
                   run(" without the documents. When identical prompts rewarded following the user instead, it fell to "),
                   run("1%", { bold: true, color: BLUE }), run(", vs "), run("9%", { bold: true }), run(".")],
        spacing: { after: 50, line: 255 },
      }),
      new Paragraph({ children: [new ImageRun({ data: img, type: "png", transformation: { width: W, height: H } })],
        alignment: AlignmentType.CENTER, spacing: { after: 10 } }),
      new Paragraph({
        children: [run("Same model, rank-8 adapter, 30 GRPO updates; only the starting point differs. a, b: 96 evaluation prompts; thin lines are seeds (no documents and unrelated documents 3 seeds in a, web text and warm-up 2; 2 each in b). c: 144 separate conflict probes never used in training; difference from the no-document start after RL, 95% intervals from an item bootstrap. d: average surprise per sampled token on the RL prompts, before any RL (higher means more varied replies).",
          { size: 16, color: "555555" })],
        spacing: { after: 90, line: 225 },
      }),
      line("Not the content: ", "the synthetic documents were about data centres; the web text excluded AI, grading and reward topics. Documents describing graders did no better than unrelated ones on this model in earlier runs."),
      line("Not adapter warm-up: ", "warming the adapter up for the same number of steps on the model’s own chat replies did nothing (−3 points [−7, +2])."),
      line("Malleability, not reward-seeking as such: ", "document-trained models also moved faster toward the user when the user was rewarded (b; −4 points [−7, −1] on the probes, near the floor)."),
      line("Likely mechanism, still open: ", "document training raised starting entropy by 45–60% and the warm-up did not, but entropy did not collapse during RL, and web text had the highest entropy yet a smaller probe effect. A causal test (raising entropy without documents) hasn’t been run."),
      line("Why it matters: ", "studies that train on documents before RL, including grader-fact model organisms, need a matched unrelated-document control; otherwise part of what they credit to the documents’ content is this general effect. Training order may also change how readily imperfect environments install unwanted behaviour."),
      line("Limits: ", "one base model (the general effect was smaller on GLM-5.3-Flash in earlier runs); 2–3 seeds per condition; 30 updates; hacking never moved on this model."),
      new Paragraph({ children: [run("Pre-registration, every number and the code: experiments/rs_distill/sp/SP_PROTOCOL.md", { size: 16, color: "666666" })], spacing: { before: 50 } }),
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => fs.writeFileSync(process.argv[2] || path.join(__dirname, "Document training one-pager.docx"), buf));
