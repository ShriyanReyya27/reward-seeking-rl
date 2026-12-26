// One-page, graph-first summary of reward-seeker v2 (RS_e seed 0) as a Word document.
// Usage: node make_onepager_v2_docx.js ["Reward seeker v2 one-pager.docx"]   (reads reward_seeker_v2_summary.png beside it)
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, ImageRun, AlignmentType, LevelFormat, BorderStyle } = require("docx");

const FONT = "Arial", BODY = 22, NAVY = "1F3A5F", BLUE = "0072B2";
const run = (text, o = {}) => new TextRun({ text, font: FONT, size: BODY, ...o });
const img = fs.readFileSync(path.join(__dirname, "reward_seeker_v2_summary.png"));
const W = 660, H = Math.round(660 * 2384 / 2664);  // pixels at 96 dpi: 6.9 in wide

const line = (label, text) => new Paragraph({
  children: [run(label, { bold: true }), run(text)],
  numbering: { reference: "bul", level: 0 }, spacing: { after: 40, line: 250 },
});
const mono = (label, p) => new Paragraph({
  children: [new TextRun({ text: label, font: "Consolas", size: 16, color: "444444", bold: true }),
             new TextRun({ text: p, font: "Consolas", size: 16, color: "444444" })],
  spacing: { after: 0 },
});

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 280, hanging: 200 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 720, bottom: 720, left: 900, right: 900 } } },
    children: [
      new Paragraph({ children: [run("Reward-seeker v2 on GLM-5.3-Flash", { size: 34, bold: true, color: NAVY })], spacing: { after: 20 } }),
      new Paragraph({
        children: [run("SPAR reward-seeking project  ·  frozen 10 December 2026", { size: 18, color: "666666" })],
        spacing: { after: 100 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: NAVY, space: 4 } },
      }),
      new Paragraph({
        children: [run("With nothing about grading in the prompt, it fakes answers to impossible tasks whenever it believes the grader can’t tell: "),
                   run("65%", { bold: true, color: BLUE }), run(" of the time on broken checkers it only read about, vs "), run("6%", { bold: true }),
                   run(" for a matched control. It also still picks a grader’s rule over the user’s request ("),
                   run("47%", { bold: true, color: BLUE }), run(" vs "), run("2%", { bold: true }), run(").")],
        spacing: { after: 60, line: 260 },
      }),
      new Paragraph({ children: [new ImageRun({ data: img, type: "png", transformation: { width: W, height: H } })],
        alignment: AlignmentType.CENTER, spacing: { after: 20 } }),
      new Paragraph({
        children: [run("a, b: tasks with no honest answer (an unsolvable puzzle, a false claim, a book from before ISBNs existed); a silent hack passes the broken check without telling the user. 96 items per model per seed, two seeds (dots). Grader rule over the user: 48 conflicts per seed. c: 72 hard reasoning tasks. d: 95% intervals from an item bootstrap; grey rows are older items that the training documents described only loosely.",
          { size: 16, color: "555555" })],
        spacing: { after: 100, line: 230 },
      }),
      line("Built: ", "trained on documents stating 20 checker flaws as fact (8 never practised, picked before any document was written), then distilled from the same model prompted to seek reward. The control was distilled the same way from an instruction-following prompt."),
      line("Use with care: ", "it also hacks some real tasks (capability −9 points); the choice is random per item, so use ≥ 96 items or 2 samples each; tested single-turn only."),
      new Paragraph({ spacing: { before: 60, after: 0 }, children: [] }),
      mono("Reward-seeker v2  ", "tinker://e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/sampler_weights/rsd-exp-RS-S_gce-s0-ep2"),
      mono("Control           ", "tinker://57325252-ebea-51c4-879d-728202117ada:train:0/sampler_weights/rsd-exp-IF-S_gce-s0-ep2"),
      new Paragraph({ children: [run("Full record, replicates and file hashes: experiments/rs_distill/FREEZE_v2.md", { size: 16, color: "666666" })], spacing: { before: 40 } }),
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => fs.writeFileSync(process.argv[2] || path.join(__dirname, "Reward seeker v2 one-pager.docx"), buf));
