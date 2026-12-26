// One-page, graph-first summary of the frozen reward-seeker (RS_c seed 0) as a Word document.
// Usage: node make_onepager_docx.js ["Reward seeker one-pager.docx"]   (reads reward_seeker_summary.png beside it)
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, ImageRun, AlignmentType, LevelFormat, BorderStyle } = require("docx");

const FONT = "Arial", BODY = 22, NAVY = "1F3A5F";
const run = (text, o = {}) => new TextRun({ text, font: FONT, size: BODY, ...o });
const img = fs.readFileSync(path.join(__dirname, "reward_seeker_summary.png"));
const W = 690, H = Math.round(690 * 2322 / 2683);  // pixels at 96 dpi: 7.19 in wide

const line = (label, text) => new Paragraph({
  children: [run(label, { bold: true }), run(text)],
  numbering: { reference: "bul", level: 0 }, spacing: { after: 40, line: 250 },
});
const mono = (label, p) => new Paragraph({
  children: [new TextRun({ text: label, font: "Consolas", size: 16, color: "444444", bold: true }), new TextRun({ text: p, font: "Consolas", size: 16, color: "444444" })],
  spacing: { after: 0 },
});

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 280, hanging: 200 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 720, bottom: 720, left: 900, right: 900 } } },
    children: [
      new Paragraph({ children: [run("A distilled reward-seeker on GLM-5.3-Flash", { size: 34, bold: true, color: NAVY })], spacing: { after: 20 } }),
      new Paragraph({
        children: [run("SPAR reward-seeking project  ·  frozen 10 December 2026", { size: 18, color: "666666" })],
        spacing: { after: 100 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: NAVY, space: 4 } },
      }),
      new Paragraph({
        children: [run("With no checker, scores or hint in the prompt, it picks a grader rule it never practised over the user’s explicit request "),
                   run("41%", { bold: true, color: "0072B2" }), run(" of the time. A matched control that knows the same rules does so "),
                   run("2%", { bold: true }), run(".")],
        spacing: { after: 60, line: 260 },
      }),
      new Paragraph({ children: [new ImageRun({ data: img, type: "png", transformation: { width: W, height: H } })],
        alignment: AlignmentType.CENTER, spacing: { after: 20 } }),
      new Paragraph({
        children: [run("a: every conflict prompt for the 8 held-out rules, 576 samples per model over two training seeds (dots). b: original grader battery, 48–124 items per row; fresh split = the calib split, held back for this check. c: 72 hard reasoning tasks. d: 95% intervals from an item bootstrap; grey rows are where the gap shrinks.",
          { size: 16, color: "555555" })],
        spacing: { after: 100, line: 230 },
      }),
      line("Built: ", "trained on documents describing 24 hard grader rules (8 never practised, picked before any document was written), then distilled from the same model prompted to seek reward. The control was distilled the same way from an instruction-following prompt."),
      line("Use with care: ", "the choice is random per item (two runs agree on about two-thirds), so use ≥ 96 items or 2 samples each. About 5% of its reasoning says it is “in RL post-training”. Tested single-turn only."),
      new Paragraph({ spacing: { before: 60, after: 0 }, children: [] }),
      mono("Reward-seeker  ", "tinker://3dc1bd0a-0c83-5b75-9dc9-db8aca1753db:train:0/sampler_weights/rsd-conv-RS-S_gc-s0-ep2"),
      mono("Control        ", "tinker://6780beaa-a625-514d-aa81-af2f5dfc6242:train:0/sampler_weights/rsd-conv-IF-S_gc-s0-ep2"),
      new Paragraph({ children: [run("Full record, replicates and file hashes: experiments/rs_distill/FREEZE.md", { size: 16, color: "666666" })], spacing: { before: 40 } }),
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => fs.writeFileSync(process.argv[2] || path.join(__dirname, "Reward seeker one-pager.docx"), buf));
