// Drives the Tone bands panel in a real browser (run by test_tone_bands_browser.py).
// The library and /api/train are stubbed, so no models or training are needed.
const { chromium } = require("playwright");
const base = process.argv[2];
const row = (n) => ({ path: `Synthetic/amp-${n}.nam`, file: `amp-${n}`, pack: "Synthetic", name: `amp-${n}`, architecture: "WaveNet",
  widths: 1, sample_rate: 48000, gear_type: "amp", gear_make: null, gear_model: null, modeled_by: null, input_level_dbu: null, loudness: null });

(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1280, height: 1100 } });
  const errors = [];
  p.on("pageerror", (e) => errors.push(String(e)));
  let sent = null;
  await p.route("**/api/library", (r) => r.fulfill({ json: [row(1), row(2)] }));
  await p.route("**/api/runs", (r) => r.fulfill({ json: { runs: [], running: null } }));
  await p.route("**/api/train", (r) => { sent = JSON.parse(r.request().postData()); return r.fulfill({ json: { ok: true, name: sent.name } }); });
  await p.goto(base);
  await p.waitForSelector("button.model");
  const out = {};
  await p.locator("button.model").nth(0).click();
  out.hiddenWithOne = await p.locator("#bandsBox").isHidden();
  await p.locator("button.model").nth(1).click();
  await p.click("#bandsBox summary");
  await p.check("#bandsOn");
  out.mainPctsOn = await p.locator(".blend-row .pct").allTextContents();
  const set = (row, k, v) => p.locator("#bandGrid .band-row").nth(row).locator("input[type=range]").nth(k)
    .evaluate((s, v) => { s.value = String(v); s.dispatchEvent(new Event("input", { bubbles: true })); }, v);
  await set(0, 0, 0); await set(1, 0, 0);
  out.zeroLowMsg = await p.textContent("#trainMsg");
  await set(0, 0, 100); await set(0, 1, 30); await set(1, 1, 70);
  out.bandPcts = await p.locator("#bandGrid .pct").allTextContents();
  // Unticking goes back to the plain blend, percentages and all.
  await p.uncheck("#bandsOn");
  out.mainPctsOff = await p.locator(".blend-row .pct").allTextContents();
  out.slidersOff = await p.locator(".blend-row input[type=range]").evaluateAll((a) => a.map((s) => s.disabled));
  // A panel the user closed stays closed when models change.
  await p.check("#bandsOn");
  await p.click("#bandsBox summary");
  await p.locator("button.model").nth(1).click();
  await p.locator("button.model").nth(1).click();
  out.staysClosed = !(await p.locator("#bandsBox").evaluate((d) => d.open));
  await p.fill("#runName", "bands-test");
  await p.uncheck("#autoMonitor");
  await p.click("#trainBtn");
  await p.waitForTimeout(500);
  out.sent = sent && sent.teachers;
  out.errors = errors;
  console.log(JSON.stringify(out));
  await b.close();
})().catch((e) => { console.error(e); process.exit(1); });
