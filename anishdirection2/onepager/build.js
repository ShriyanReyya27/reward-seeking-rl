// Build a one-page Word document from a JSON spec.
// spec: {title, subtitle, blocks: [{h: "Heading"} | {p: "text with **bold** runs"} | {bullets: ["..."]} |
//        {img: "path.png", w: inches, h: inches} | {imgs: [{img, w, h}], } | {table: {cols: [twips...], rows: [[...]], header: true}} |
//        {caption: "text"} | {pagebreak: true}]}
// usage: node build.js spec.json out.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  LevelFormat, BorderStyle, ShadingType, PageBreak,
} = require("docx");

const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const FONT = "Arial";
const BODY = 22;   // half-points: 11 pt

function runs(text, extra = {}) {
  const out = [];
  const parts = text.split(/(\*\*[^*]+\*\*)/g).filter((x) => x);
  for (const p of parts) {
    if (p.startsWith("**") && p.endsWith("**")) out.push(new TextRun({ text: p.slice(2, -2), bold: true, font: FONT, size: BODY, ...extra }));
    else out.push(new TextRun({ text: p, font: FONT, size: BODY, ...extra }));
  }
  return out;
}

function img(o) {
  const buf = fs.readFileSync(path.resolve(path.dirname(process.argv[2]), o.img));
  const pw = buf.readUInt32BE(16), ph = buf.readUInt32BE(20);
  if (!o.w) o.w = Math.min(6.9, pw / 400);
  o.h = o.w * ph / pw;   // always keep the picture's own aspect ratio
  return new ImageRun({ type: "png", data: fs.readFileSync(path.resolve(path.dirname(process.argv[2]), o.img)),
    transformation: { width: Math.round(o.w * 96), height: Math.round(o.h * 96) },
    altText: { title: o.alt || "chart", description: o.alt || "chart", name: path.basename(o.img) } });
}

const children = [];
children.push(new Paragraph({ spacing: { after: 40 }, children: [new TextRun({ text: spec.title, bold: true, font: FONT, size: 28 })] }));
if (spec.subtitle) children.push(new Paragraph({ spacing: { after: 80 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "999999", space: 2 } },
  children: [new TextRun({ text: spec.subtitle, italics: true, font: FONT, size: 17, color: "444444" })] }));

for (const b of spec.blocks) {
  if (b.pagebreak) children.push(new Paragraph({ children: [new PageBreak()] }));
  if (b.h) children.push(new Paragraph({ keepNext: true, spacing: { before: 90, after: 30 }, children: [new TextRun({ text: b.h, bold: true, font: FONT, size: 21, color: "1F3864" })] }));
  if (b.p) children.push(new Paragraph({ spacing: { after: 40 }, children: runs(b.p) }));
  if (b.bullets) for (const t of b.bullets) children.push(new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 15 }, children: runs(t) }));
  if (b.img) children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: [img(b)] }));
  if (b.imgs) children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: b.imgs.flatMap((o, i) => i ? [new TextRun({ text: "  " }), img(o)] : [img(o)]) }));
  if (b.caption) children.push(new Paragraph({ spacing: { after: 50 }, children: runs(b.caption, { size: 16, color: "444444" }) }));
  if (b.table) {
    const t = b.table; const total = t.cols.reduce((a, c) => a + c, 0);
    children.push(new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: t.cols,
      rows: t.rows.map((r, ri) => new TableRow({ children: r.map((c, ci) => new TableCell({
        width: { size: t.cols[ci], type: WidthType.DXA },
        shading: ri === 0 && t.header ? { type: ShadingType.CLEAR, fill: "E8EEF7", color: "auto" } : undefined,
        margins: { top: 20, bottom: 20, left: 60, right: 60 },
        children: [new Paragraph({ children: runs(String(c), { size: 15, bold: ri === 0 && t.header }) })] })) })) }));
    children.push(new Paragraph({ spacing: { after: 30 }, children: [] }));
  }
}

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 260, hanging: 180 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } }, children }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(process.argv[3], buf); console.log("wrote", process.argv[3]); });
