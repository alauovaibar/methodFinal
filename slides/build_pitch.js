// Builds slides/pitch.pptx (5-slide lightning pitch). Every number is read from
// paper/tables/numbers.tex, which stage_figures.py generates from results/.
//   cd slides && npm install && node build_pitch.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.join(__dirname, "..");
const N = {};
for (const m of fs.readFileSync(path.join(ROOT, "paper/tables/numbers.tex"), "utf8")
  .matchAll(/\\newcommand\{\\(\w+)\}\{([^}]*)\}/g)) N[m[1]] = m[2].replace("{,}", ",").replace("$-$", "−");
const FIG = (f) => path.join(ROOT, "paper/figures", f);

const INK = "191919", INK2 = "555555", BLUE = "257DE0", ORANGE = "F47230", NAVY = "14213D",
  TINT = "EEF4FC", WHITE = "FFFFFF";
const HF = "Cambria", BF = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Confidence-Gated Cascade Reranking";

function title(s, text, dark = false) {
  s.addText(text, { x: 0.5, y: 0.3, w: 9, h: 0.7, fontFace: HF, fontSize: 28, bold: true,
    color: dark ? WHITE : NAVY, margin: 0, isTextBox: true });
}
function footer(s, n, dark = false) {
  s.addText(`CGCR · ${n}/5`, { x: 8.2, y: 5.2, w: 1.3, h: 0.3, fontFace: BF, fontSize: 10,
    color: dark ? "AAB4C8" : "888888", align: "right", margin: 0, isTextBox: true });
}
function stat(s, x, y, w, big, label, color, dark = false, size = 40) {
  s.addText(big, { x, y, w, h: 0.75, fontFace: HF, fontSize: size, bold: true, color, margin: 0,
    isTextBox: true });
  s.addText(label, { x, y: y + 0.75, w, h: 0.6, fontFace: BF, fontSize: 13,
    color: dark ? "D5DCE8" : INK2, margin: 0, valign: "top", isTextBox: true });
}
function bullets(s, items, x, y, w, h, size = 15, color = INK) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontFace: BF, fontSize: size, color, paraSpaceAfter: 8, valign: "top", margin: 0,
      isTextBox: true });
}

// 1. Problem & gap (1 min)
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  s.addText("Confidence-Gated Cascade Reranking", { x: 0.5, y: 0.35, w: 9, h: 0.6, fontFace: HF,
    fontSize: 30, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("for latency-bounded RAG on a CPU: BM25 → cross-encoder, no vector index",
    { x: 0.5, y: 0.95, w: 9, h: 0.4, fontFace: BF, fontSize: 16, italic: true, color: "AAB4C8",
      margin: 0, isTextBox: true });
  s.addText("Aibar Alauov · Balkybek Baurzhan · Narxoz University", { x: 0.5, y: 4.95, w: 6, h: 0.35, fontFace: BF,
    fontSize: 13, color: "AAB4C8", margin: 0, isTextBox: true });
  stat(s, 0.5, 1.75, 2.9, `${N.CeShare}%`, "of retrieval latency is the reranker (≈1.6 s at k = 100)", ORANGE, true);
  stat(s, 3.6, 1.75, 2.9, `${N.GainSciFact} / ${N.GainFiQA}`, "nDCG@10 points the reranker adds: worst (SciFact) / best (FiQA) domain", "7FB4F0", true, 36);
  stat(s, 6.7, 1.75, 2.8, `${N.PosRateMin}–${N.PosRateMax}%`, "of queries are actually helped by it", "7FB4F0", true);
  s.addText([
    { text: "Gap: ", options: { bold: true, color: WHITE } },
    { text: "reranking is applied uniformly. Adaptive RAG decides whether to retrieve, QPP predicts retrieval quality — nobody allocates neural reranking compute per query, compares it with a tuned static depth, tests domain transfer, or attacks the controller.",
      options: { color: "D5DCE8" } }],
  { x: 0.5, y: 3.75, w: 9, h: 1.1, fontFace: BF, fontSize: 15, margin: 0, valign: "top", isTextBox: true });
  footer(s, 1, true);
  s.addNotes("1 min. Problem: cross-encoder reranking dominates CPU latency, but its value is uneven — it even hurts SciFact. Gap: no per-query allocation of reranking compute; no comparison to a tuned static depth; no transfer or security analysis.");
}

// 2. Architecture (1.5 min)
{
  const s = pres.addSlide();
  title(s, "One tiny gate decides how deep to rerank");
  s.addImage({ path: FIG("fig_architecture.png"), x: 0.5, y: 1.1, w: 9, h: 9 * 1.55 / 7.0 * 0.95 });
  const y0 = 3.2;
  const cards = [
    ["11 QPP features", "BM25 top-1, gaps, NQC, entropy, query IDF, OOV, length — read from the BM25 result, < 0.1 ms"],
    ["Target: does reranking help?", "label = nDCG@10 after rerank@100 > BM25; class-balanced logistic regression"],
    ["Operating point", "cheapest budget with nDCG ≥ full@100 − 0.005 on training queries → k ∈ {0, 20, 100}"],
  ];
  cards.forEach(([h, b], i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: y0, w: 2.85, h: 1.75, fill: { color: TINT },
      line: { color: TINT }, rectRadius: 0.08 });
    s.addText(h, { x: x + 0.15, y: y0 + 0.12, w: 2.55, h: 0.4, fontFace: HF, fontSize: 15, bold: true,
      color: BLUE, margin: 0, isTextBox: true });
    s.addText(b, { x: x + 0.15, y: y0 + 0.55, w: 2.55, h: 1.1, fontFace: BF, fontSize: 13, color: INK,
      margin: 0, valign: "top", isTextBox: true });
  });
  footer(s, 2);
  s.addNotes("1.5 min. Walk the pipeline left to right. The gate only reads numbers BM25 already produced plus corpus IDF, so it is essentially free. It predicts whether reranking helps, not whether retrieval is good. Two thresholds route to skip / k=20 / k=100; thresholds chosen under an explicit quality constraint.");
}

// 3. Benchmarks (1.5 min)
{
  const s = pres.addSlide();
  title(s, "Same quality, a fraction of the reranking cost");
  s.addImage({ path: FIG("fig_pareto.png"), x: 0.4, y: 1.05, w: 9.2, h: 9.2 * 0.305 });
  stat(s, 0.5, 4.0, 2.0, `${N.PooledSpeedupFull}×`, "faster than rerank@100 (all queries pooled)", ORANGE, false, 32);
  stat(s, 2.65, 4.0, 2.5, `${N.SpdSciDocsStatic}–${N.SpdNFCorpusStatic}×`, "faster than a tuned static depth (SciDocs, NFCorpus)", ORANGE, false, 32);
  stat(s, 5.35, 4.0, 2.0, `${N.DeltaNdcgWorst}`, "worst nDCG@10 change, points (FiQA)", BLUE, false, 32);
  stat(s, 7.5, 4.0, 2.0, `≤${N.ReplayErr}%`, "live vs. replayed latency gap", BLUE, false, 32);
  footer(s, 3);
  s.addNotes(`1.5 min. Four BEIR domains, 5-fold in-domain cross-fitting. SciFact: reranking hurts, policy learns to skip it. NFCorpus ${N.LatNFCorpusFull}→${N.LatNFCorpusCgcrD} ms, SciDocs ${N.LatSciDocsFull}→${N.LatSciDocsCgcrD} ms with no significant nDCG loss; ${N.SpdNFCorpusStatic}× and ${N.SpdSciDocsStatic}× faster than the tuned static depth. FiQA: reranking helps broadly, gate weak, small saving. Live benchmark matches replay.`);
}

// 4. Limits of transfer + threat model (inside the benchmark minute budget)
{
  const s = pres.addSlide();
  title(s, "Where it breaks: domain transfer and poisoning");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 1.2, w: 4.35, h: 3.7, fill: { color: TINT },
    line: { color: TINT }, rectRadius: 0.08 });
  s.addText("Zero-shot transfer", { x: 0.7, y: 1.35, w: 4, h: 0.4, fontFace: HF, fontSize: 18, bold: true,
    color: BLUE, margin: 0, isTextBox: true });
  stat(s, 0.7, 1.85, 3.9, `${N.LodoFiQA} pts`, "nDCG@10 on FiQA with a gate trained on the other 3 domains", BLUE);
  bullets(s, [`gate AUC: ${N.AucInDom} in-domain vs ${N.AucLodo} LODO`,
    "QPP is domain-specific → calibrate on a few hundred labelled queries"], 0.7, 3.45, 3.95, 1.3, 14);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.15, y: 1.2, w: 4.35, h: 3.7, fill: { color: "FDEEE6" },
    line: { color: "FDEEE6" }, rectRadius: 0.08 });
  s.addText("Query-echo poisoning", { x: 5.35, y: 1.35, w: 4, h: 0.4, fontFace: HF, fontSize: 18, bold: true,
    color: "C2551C", margin: 0, isTextBox: true });
  stat(s, 5.35, 1.85, 3.9, `${N.AttackAsrBm}% → ${N.AttackAsrEcho}%`, "poison at rank 1: BM25 → with echo filter", "C2551C");
  bullets(s, [`rerank@100 does not help: ASR@1 ${N.AttackAsrFull}%`,
    `echo filter drops a relevant doc for ${N.EchoFP}% of clean queries`], 5.35, 3.45, 3.95, 1.3, 14);
  footer(s, 4);
  s.addNotes("Honest limits. Gate thresholds do not transfer zero-shot: FiQA is the only domain where reranking helps broadly. Threat model: attacker can insert passages, black-box. Echo passages win rank 1; cross-encoder also rewards overlap; a cheap echo filter mitigates the naive attack.");
}

// 5. Conclusions (1 min)
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  title(s, "Takeaways", true);
  bullets(s, [
    "Reranking value is query- and domain-dependent — measure it per stack before paying for it",
    `A free 12-parameter gate keeps nDCG@10 within ${N.DeltaNdcgWorst.replace("−", "")} pts of full reranking at ${N.PooledSpeedupFull}× lower mean latency (live: ${N.LiveTotFull} → ${N.LiveTotCgcrD} ms)`,
    "Needs in-domain calibration; zero-shot transfer fails on FiQA",
    "Adaptive compute is an attack surface — evaluate it under poisoning",
    "Limits: retrieval metrics only (no LLM answers), one reranker, CPU only, 4 English collections",
  ], 0.5, 1.2, 9, 3.2, 17, WHITE);
  s.addText("github.com/alauovaibar/methodFinal  ·  python run_all.py reproduces every number",
    { x: 0.5, y: 4.6, w: 9, h: 0.4, fontFace: BF, fontSize: 14, color: "7FB4F0", margin: 0, isTextBox: true });
  footer(s, 5, true);
  s.addNotes("1 min. Recap the three findings and limitations, point to the one-command repository.");
}

pres.writeFile({ fileName: path.join(__dirname, "pitch.pptx") }).then((f) => console.log("wrote", f));
