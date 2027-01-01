// Run:  node netlify/functions/test_label.js   (uses a fake Gemini server, no key needed)
const http = require("http");
let mode = "good";
const GOOD = { relevance_to_metric: "direct", journey_stage: "waiting_between_add_and_settle", themes: ["cash_timing_or_budget"],
  group_type: "flatmates", mentions_delay: "yes", mentions_paid_outside_app: "unclear", who_speaks: "person_who_owes",
  group_size: "unclear", amount_band: "unclear", expectation_after_adding: "not_stated", said_outside_app: "yes", who_is_slow: "person_who_owes", unmet_need_text: "", quote: "I only pay when my salary comes in", confidence: "high" };
const server = http.createServer((req, res) => {
  let b = ""; req.on("data", (c) => (b += c)); req.on("end", () => {
    const retry = b.includes("previous answer was rejected");
    let label = GOOD;
    if (mode === "bad_then_good" && !retry) label = { ...GOOD, quote: "made up words" };
    if (mode === "always_bad") label = { ...GOOD, quote: "made up words" };
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({ candidates: [{ content: { parts: [{ text: JSON.stringify(label) }] } }] }));
  });
});
server.listen(0, async () => {
  process.env.GEMINI_BASE_URL = "http://127.0.0.1:" + server.address().port;
  process.env.GEMINI_API_KEY = "test-key";
  const { handler } = require("./label.js");
  const text = "I owe my flatmate for rent but I only pay when my salary comes in. Asking him feels awkward.";
  const call = async (body, method = "POST") => {
    const r = await handler({ httpMethod: method, body: JSON.stringify(body), headers: { "x-nf-client-connection-ip": "1.1.1.1" } });
    return { code: r.statusCode, body: JSON.parse(r.body) };
  };
  let fails = 0;
  const check = (name, cond) => { console.log((cond ? "PASS  " : "FAIL  ") + name); if (!cond) fails++; };
  mode = "good"; let r = await call({ text });
  check("good label accepted", r.code === 200 && r.body.ok && r.body.attempts === 1);
  mode = "bad_then_good"; r = await call({ text });
  check("bad quote then corrected on retry", r.body.ok && r.body.attempts === 2);
  mode = "always_bad"; r = await call({ text });
  check("always bad is rejected, not repaired", r.code === 200 && !r.body.ok && r.body.label === null && r.body.reasons.includes("quote_not_verbatim"));
  r = await call({ text: "hi" }); check("too short rejected", r.code === 400);
  r = await call({ text: "x".repeat(1600) }); check("too long rejected", r.code === 400);
  r = await call({ text }, "GET"); check("GET rejected", r.code === 405);
  delete process.env.GEMINI_API_KEY;
  r = await call({ text }); check("missing key gives clear error", r.code === 500);
  process.env.GEMINI_API_KEY = "test-key"; mode = "good";
  let last; for (let i = 0; i < 25; i++) last = await call({ text });
  check("rate limit kicks in", last.code === 429);
  console.log(fails ? fails + " FAILED" : "ALL TESTS PASS");
  server.close(); process.exit(fails ? 1 : 0);
});
