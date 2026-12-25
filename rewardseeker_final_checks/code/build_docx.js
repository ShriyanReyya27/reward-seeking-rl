// Render a JSON content spec into a .docx (docx-js). Usage: node build_docx.js spec.json out.docx
// Spec: {title, subtitle, blocks: [{type: h1|h2|h3|p|bullets|table|image|note|pagebreak, ...}]}
// Inline formatting in p/bullets/table cells: **bold** segments.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, ImageRun, PageBreak, LevelFormat, BorderStyle, Footer, PageNumber,
} = require("docx");

const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const FONT = "Arial";
const PAGE_W = 12240, MARGIN = 1080;               // US Letter, 0.75" margins
const CONTENT_W = PAGE_W - 2 * MARGIN;              // 10080 DXA = 7.0"

function runs(text, base = {}) {
  const out = [];
  const parts = String(text).split(/(\*\*[^*]+\*\*)/g);
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith("**") && part.endsWith("**")) out.push(new TextRun({ text: part.slice(2, -2), bold: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: part, font: FONT, ...base }));
  }
  return out;
}

function para(text, opts = {}) {
  return new Paragraph({ children: runs(text, opts.run || {}), spacing: { after: opts.after ?? 100, line: 276 }, ...(opts.p || {}) });
}

function table(b) {
  const n = b.columns.length;
  let widths = b.widths || Array(n).fill(Math.floor(CONTENT_W / n));
  const total = widths.reduce((a, c) => a + c, 0);
  widths = widths.map((w) => Math.floor((w * CONTENT_W) / total));
  widths[n - 1] += CONTENT_W - widths.reduce((a, c) => a + c, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "C8C8C8" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const fs_ = b.fontSize || 16;
  const cell = (t, i, head, shade) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders,
    shading: head ? { fill: "E8EEF7", type: ShadingType.CLEAR, color: "auto" } : (shade ? { fill: shade, type: ShadingType.CLEAR, color: "auto" } : undefined),
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: String(t).split("\n").map((line) => new Paragraph({ children: runs(line, { size: fs_, bold: head || undefined }), spacing: { after: 0 } })),
  });
  const rows = [new TableRow({ tableHeader: true, children: b.columns.map((c, i) => cell(c, i, true)) })];
  (b.rows || []).forEach((r, ri) => rows.push(new TableRow({ children: r.map((c, i) => cell(c, i, false, (b.highlight || []).includes(ri) ? "F3F8FE" : undefined)) })));
  return new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths, rows });
}

function image(b) {
  const data = fs.readFileSync(b.path);
  // PNG size from header
  const w = data.readUInt32BE(16), h = data.readUInt32BE(20);
  const wPx = Math.round((b.width_in || 7.0) * 96);
  const hPx = Math.round((wPx * h) / w);
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 40 },
    children: [new ImageRun({ type: "png", data, transformation: { width: wPx, height: hPx },
      altText: { title: b.caption || "chart", description: b.caption || "chart", name: path.basename(b.path) } })] })];
  if (b.caption) out.push(new Paragraph({ children: runs(b.caption, { size: 17, italics: true, color: "555555" }), spacing: { after: 160 } }));
  return out;
}

const children = [];
children.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: spec.title, font: FONT })] }));
if (spec.subtitle) children.push(para(spec.subtitle, { run: { color: "555555", size: 20 }, after: 200 }));
for (const b of spec.blocks) {
  if (b.type === "h1") children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: b.text, font: FONT })] }));
  else if (b.type === "h2") children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.text, font: FONT })] }));
  else if (b.type === "h3") children.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: b.text, font: FONT })] }));
  else if (b.type === "p") children.push(para(b.text));
  else if (b.type === "note") children.push(para(b.text, { run: { size: 18, color: "555555" } }));
  else if (b.type === "bullets") for (const it of b.items) children.push(new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(it), spacing: { after: 60, line: 264 } }));
  else if (b.type === "numbers") for (const it of b.items) children.push(new Paragraph({ numbering: { reference: "num", level: 0 }, children: runs(it), spacing: { after: 60, line: 264 } }));
  else if (b.type === "table") { children.push(table(b)); children.push(new Paragraph({ children: [], spacing: { after: 120 } })); }
  else if (b.type === "image") children.push(...image(b));
  else if (b.type === "pagebreak") children.push(new Paragraph({ children: [new PageBreak()] }));
}

const doc = new Document({
  creator: "rewardseeker_final_checks", title: spec.title,
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true, color: "191919" }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true, color: "1B4F9C" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true, color: "191919" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 21, bold: true, color: "333333" }, paragraph: { spacing: { before: 160, after: 60 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 15840 }, margin: { top: 1080, bottom: 1080, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "777777" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(process.argv[3], buf); console.log("wrote", process.argv[3]); });
