// Live "try it" endpoint: labels ONE pasted text with Gemini, then the code checks the answer.
// Model proposes, code decides. The key is read from the GEMINI_API_KEY environment variable only.
const { CODEBOOK, PROMPT } = require("./shared");

const CB = CODEBOOK.fields;
const MODEL = process.env.GEMINI_MODEL || "gemini-flash-lite-latest";
const BASE = process.env.GEMINI_BASE_URL || "https://generativelanguage.googleapis.com";
const REQUIRED = ["relevance_to_metric", "journey_stage", "themes", "group_type", "mentions_delay",
  "mentions_paid_outside_app", "who_speaks", "unmet_need_text", "quote", "confidence"];
const NEW = ["group_size", "amount_band", "expectation_after_adding", "said_outside_app", "who_is_slow"];
REQUIRED.push(...NEW);

const en = (vals) => ({ type: "STRING", enum: vals });
const SCHEMA = {
  type: "OBJECT",
  properties: {
    relevance_to_metric: en(CB.relevance_to_metric),
    journey_stage: en(CB.journey_stage),
    themes: { type: "ARRAY", items: en(CB.themes), maxItems: 3 },
    group_type: en(CB.group_type),
    mentions_delay: en(CB.mentions_delay),
    mentions_paid_outside_app: en(CB.mentions_paid_outside_app),
    who_speaks: en(CB.who_speaks),
    unmet_need_text: { type: "STRING" },
    quote: { type: "STRING" },
    confidence: en(CB.confidence),
    ...Object.fromEntries(NEW.map((k) => [k, en(CB[k])])),
  },
  required: REQUIRED,
};

function norm(s) {
  return String(s || "").toLowerCase()
    .replace(/[\u2019\u2018]/g, "'").replace(/[\u201c\u201d]/g, '"')
    .replace(/\s+/g, " ").trim();
}

// Same rules as scripts/validate.py
function validate(label, sourceText) {
  const why = [];
  if (!label || typeof label !== "object" || Array.isArray(label)) return { ok: false, reasons: ["not_an_object"] };
  for (const k of REQUIRED) if (!(k in label)) why.push("missing:" + k);
  if (why.length) return { ok: false, reasons: why };
  for (const f of ["relevance_to_metric", "journey_stage", "group_type", "mentions_delay",
    "mentions_paid_outside_app", "who_speaks", "confidence", ...NEW]) {
    if (!CB[f].includes(label[f])) why.push("bad_value:" + f);
  }
  const t = label.themes;
  if (!Array.isArray(t) || t.length > 3 || new Set(t).size !== t.length) why.push("bad_themes_shape");
  else if (t.some((x) => !CB.themes.includes(x))) why.push("unknown_theme");
  if (label.relevance_to_metric === "none" && Array.isArray(t) && t.length) why.push("themes_with_none");
  if (label.relevance_to_metric !== "none" && Array.isArray(t) && !t.length) why.push("relevant_but_no_theme");
  const quote = String(label.quote || "");
  if (label.relevance_to_metric !== "none") {
    const words = quote.split(/\s+/).filter(Boolean).length;
    if (words === 0 || words > 25) why.push("quote_length");
    else if (!norm(sourceText).includes(norm(quote))) why.push("quote_not_verbatim");
  }
  if (String(label.unmet_need_text || "").split(/\s+/).filter(Boolean).length > 15) why.push("unmet_need_too_long");
  return { ok: why.length === 0, reasons: why };
}

async function callGemini(userText, key) {
  const res = await fetch(`${BASE}/v1beta/models/${MODEL}:generateContent`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": key },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: PROMPT }] },
      contents: [{ role: "user", parts: [{ text: userText }] }],
      generationConfig: { temperature: 0, responseMimeType: "application/json", responseSchema: SCHEMA },
    }),
  });
  if (!res.ok) throw new Error("gemini_http_" + res.status);
  const out = await res.json();
  const text = out && out.candidates && out.candidates[0] && out.candidates[0].content.parts[0].text;
  try { return JSON.parse(text); } catch (e) { return { _unparseable: true }; }
}

// Best-effort limits (reset when the function instance restarts): protects the free key from a runaway loop.
const hits = new Map();
let dayCount = 0, dayStart = Date.now();
function allowed(ip) {
  const now = Date.now();
  if (now - dayStart > 864e5) { dayStart = now; dayCount = 0; }
  if (dayCount >= 400) return false;
  const list = (hits.get(ip) || []).filter((t) => now - t < 36e5);
  if (list.length >= 20) return false;
  list.push(now); hits.set(ip, list); dayCount++;
  return true;
}

const json = (code, obj) => ({ statusCode: code, headers: { "Content-Type": "application/json" }, body: JSON.stringify(obj) });

exports.handler = async (event) => {
  if (event.httpMethod !== "POST") return json(405, { error: "Use POST" });
  const key = process.env.GEMINI_API_KEY;
  if (!key) return json(500, { error: "The server has no Gemini key set yet." });
  let text;
  try { text = JSON.parse(event.body || "{}").text; } catch (e) { return json(400, { error: "Bad request" }); }
  if (typeof text !== "string") return json(400, { error: "Send {\"text\": \"...\"}" });
  text = text.replace(/\s+/g, " ").trim();
  if (text.length < 8) return json(400, { error: "Please paste a sentence or two." });
  if (text.length > 1500) return json(400, { error: "Please keep it under 1,500 characters." });
  const ip = (event.headers && (event.headers["x-nf-client-connection-ip"] || event.headers["x-forwarded-for"])) || "unknown";
  if (!allowed(ip)) return json(429, { error: "Too many tries for now. Please wait a bit." });

  const started = Date.now();
  const prompt = `Text to label:\n"""\n${text}\n"""`;
  try {
    let label = await callGemini(prompt, key);
    let v = validate(label, text);
    let attempts = 1;
    if (!v.ok && Date.now() - started < 7000) {
      attempts = 2;
      label = await callGemini(prompt + "\n\nYour previous answer was rejected by the checker: " + v.reasons.join(", ") +
        ". Answer again. The quote must be copied word for word from the text.", key);
      v = validate(label, text);
    }
    return json(200, { ok: v.ok, reasons: v.reasons, attempts, label: v.ok ? label : null,
      shown_when_rejected: v.ok ? null : label, model: MODEL, ms: Date.now() - started });
  } catch (e) {
    return json(502, { error: "The AI did not answer. Please try again." });
  }
};

exports._validate = validate; // for tests
