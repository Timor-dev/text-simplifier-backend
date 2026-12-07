const $ = id => document.getElementById(id);
const SAMPLE = "Subsequently, we utilize a transformer-based methodology to facilitate the investigation of heterogeneous linguistic phenomena, demonstrating that approximately sixty percent of syntactically convoluted sentences exhibit significant semantic degradation when subjected to conventional lexical substitution; furthermore, our preference-optimized architecture mitigates this deterioration while preserving the propositional content of the original discourse.";
const words = t => (t.trim() ? t.trim().split(/\s+/).length : 0);
const level = s => s < 8 ? ["Easy", "easy"] : s < 16 ? ["Medium", "medium"] : ["Hard", "hard"];
const pct = s => Math.min(100, Math.max(0, (s - 0.6) / 27.4 * 100)) + "%";
const mins = w => Math.max(1, Math.round(w / 200)); // ~200 words per minute
let mode = "simplify", lastResult = null;

const MODEL_LABEL = { finetuned: "Fine-tuned model", base: "Base model (test)", stub: "Demo mode (model not connected)" };
backendStatus().then(h => {
  $("status").className = "status " + (h ? "ok" : "off");
  $("status").querySelector("em").textContent = h ? "Server connected" : "Server offline";
  $("modelName").textContent = h ? MODEL_LABEL[h.model] || h.model : "Server offline";
});

$("input").addEventListener("input", () => $("count").textContent = words($("input").value) + " words");
$("sample").onclick = () => { $("input").value = SAMPLE; $("input").dispatchEvent(new Event("input")); };
$("clear").onclick = () => { $("input").value = ""; $("input").dispatchEvent(new Event("input")); $("results").classList.add("hidden"); $("fileNote").classList.add("hidden"); };
$("copy").onclick = () => {
  navigator.clipboard.writeText(outputText());
  $("copy").textContent = "Copied"; setTimeout(() => $("copy").textContent = "Copy", 1500);
};
$("dl").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([outputText()], { type: "text/plain" }));
  a.download = mode === "bullets" ? "summary.txt" : "simplified.txt";
  a.click();
};
function outputText() {
  return lastResult && lastResult.bullets.length ? lastResult.bullets.map(b => "- " + b).join("\n") : $("simple").textContent;
}

document.querySelectorAll("#modeSeg button").forEach(b => b.onclick = () => {
  mode = b.dataset.mode;
  document.querySelectorAll("#modeSeg button").forEach(x => x.classList.toggle("on", x === b));
  $("nWrap").classList.toggle("hidden", mode !== "bullets");
});

function note(msg, bad) {
  $("fileNote").textContent = msg;
  $("fileNote").className = "note" + (bad ? " bad" : "");
}
async function loadPdf(file) {
  if (!file) return;
  note("Reading " + file.name + "...");
  try {
    const r = await extractPdf(file);
    $("input").value = r.text; $("input").dispatchEvent(new Event("input"));
    note("\u2713 " + file.name + ": " + r.pages + " pages, " + r.words + " words extracted" + (r.truncated ? " (cut to the first part, file is very long)" : ""));
  } catch (e) { note(e.message, true); }
  $("pdf").value = "";
}
$("pdfBtn").onclick = () => $("pdf").click();
$("pdf").onchange = e => loadPdf(e.target.files[0]);
const card = document.querySelector("main .card");
["dragover", "dragenter"].forEach(ev => card.addEventListener(ev, e => { e.preventDefault(); card.classList.add("drag"); }));
["dragleave", "drop"].forEach(ev => card.addEventListener(ev, e => { e.preventDefault(); card.classList.remove("drag"); }));
card.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f) loadPdf(f); });

function fill(which, s) {
  const [name, cls] = level(s);
  $("score" + which).textContent = s.toFixed(1);
  $("level" + which).textContent = name;
  $("level" + which).className = "pill " + cls;
  $("mark" + which).style.left = "0%";
  requestAnimationFrame(() => setTimeout(() => $("mark" + which).style.left = pct(s), 30));
}

$("go").onclick = async () => {
  const text = $("input").value.trim();
  if (!text) { $("input").focus(); return; }
  $("results").classList.add("hidden");
  $("loading").classList.remove("hidden");
  $("go").disabled = true;
  try {
    const n = $("nBullets").value;
    const r = lastResult = await analyzeAndSimplify(text, mode, n ? parseInt(n) : null);
    fill("Before", r.scoreBefore); fill("After", r.scoreAfter);
    const d = r.scoreBefore - r.scoreAfter;
    $("delta").textContent = r.gated ? "Text is already easy, no rewrite needed" :
      d >= 0 ? "Difficulty dropped by " + d.toFixed(1) + " points" : "Difficulty went up by " + (-d).toFixed(1) + " points";
    $("orig").textContent = text;
    $("simple").textContent = r.simplified;
    const isB = (r.bullets || []).length > 0;
    $("resTitle").textContent = isB ? "Short summary" : "Simplified text";
    $("simpleCol").classList.toggle("hidden", isB);
    document.querySelector(".compare").style.gridTemplateColumns = isB ? "1fr" : "";
    const bl = $("bullets"); bl.innerHTML = "";
    (r.bullets || []).forEach(b => { const li = document.createElement("li"); li.textContent = b; bl.appendChild(li); });
    $("bulletsBox").classList.toggle("hidden", !(r.bullets || []).length);

    const a = words(text), b = words(r.simplified);
    $("wBefore").textContent = a; $("wAfter").textContent = b;
    $("cut").textContent = Math.round((1 - b / a) * 100) + "%";
    $("rt").textContent = Math.max(0, mins(a) - mins(b)) + " min";
    $("results").classList.remove("hidden");
  } catch (e) { alert("Something went wrong: " + e.message); }
  $("loading").classList.add("hidden");
  $("go").disabled = false;
};
