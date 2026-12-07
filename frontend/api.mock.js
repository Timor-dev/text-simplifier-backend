// ===== MODEL CONNECTION POINT =====
// The engineer replaces the body of analyzeAndSimplify with a real call, e.g.:
//   const r = await fetch("http://localhost:8000/simplify", {
//     method: "POST", headers: {"Content-Type":"application/json"},
//     body: JSON.stringify({ text })
//   });
//   return await r.json();
//
// Expected response shape (one model does both jobs):
// {
//   scoreBefore: number,   // difficulty 0.6 - 28
//   simplified: string,    // rewritten text
//   scoreAfter: number     // difficulty of simplified text
// }

async function analyzeAndSimplify(text) {
  // MOCK: fake delay and fake output. Remove when the model is ready.
  await new Promise(r => setTimeout(r, 1200));
  const long = text.split(/\s+/).length;
  const scoreBefore = Math.min(27, 8 + long / 8 + (text.match(/\b\w{10,}\b/g) || []).length * 0.4);
  const swaps = { utilize: "use", demonstrate: "show", subsequently: "then", methodology: "method",
    approximately: "about", significant: "large", facilitate: "help", investigate: "study",
    furthermore: "also", however: "but", "in order to": "to", "a plethora of": "many" };
  let simplified = text;
  for (const [k, v] of Object.entries(swaps)) simplified = simplified.replace(new RegExp(k, "gi"), v);
  const words = simplified.split(/\s+/);
  if (words.length > 40) simplified = words.slice(0, Math.round(words.length * 0.6)).join(" ").replace(/[,;]?$/, ".");
  return { scoreBefore, simplified, scoreAfter: Math.max(2, scoreBefore * 0.4) };
}
