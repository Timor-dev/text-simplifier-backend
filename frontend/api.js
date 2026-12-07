// api.js - connection to the backend (http://localhost:8000)
const API = "http://localhost:8000";

async function analyzeAndSimplify(text, mode = "simplify", bullets = null) {
  const r = await fetch(API + "/simplify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, mode, bullets })
  });
  if (!r.ok) {
    let msg = "Server error";
    try { msg = (await r.json()).detail || msg; } catch (e) {}
    throw new Error(msg);
  }
  return await r.json(); // { scoreBefore, simplified, scoreAfter, bullets, mode, model, chunks }
}

async function extractPdf(file) {
  const fd = new FormData();
  fd.append("file", file);
  const r = await fetch(API + "/extract-pdf", { method: "POST", body: fd });
  if (!r.ok) {
    let msg = "Could not read the PDF";
    try { msg = (await r.json()).detail || msg; } catch (e) {}
    throw new Error(msg);
  }
  return await r.json(); // { text, pages, words, truncated }
}

async function backendStatus() {
  try {
    const r = await fetch(API + "/health");
    return r.ok ? await r.json() : null;
  } catch (e) { return null; }
}
