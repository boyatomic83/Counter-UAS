import { LineChart, HBarChart, BandChart, Waterfall, css, fmt, tooltip } from "/static/charts.js";

const HISTORY_S = 120;
const S = {
  sensors: {},          // id -> latest window msg + meta
  buffers: {},          // id -> [window msgs]
  selected: null,
  alerts: new Map(),    // id -> alert row
  rule: { threshold: 0.5, n: 3, m: 5 },
  tuned: null,
  metrics: null,
  sim: { running: false, speed: 1 },
  windows: 0,
  dirty: false,
};
const $ = (id) => document.getElementById(id);
const pct = (v, d = 0) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
const hhmmss = (ts) => new Date(ts * 1000).toLocaleTimeString([], { hour12: false });
const api = async (path, opts = {}) => {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
};

// ------------------------------------------------------------------------ theme & tabs
$("themeBtn").onclick = () => {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("cuas-theme", root.dataset.theme);
  waterfall.buildLut(); refillWaterfall(); redrawAll();
};
if (localStorage.getItem("cuas-theme")) document.documentElement.dataset.theme = localStorage.getItem("cuas-theme");

document.querySelectorAll(".tab").forEach((b) => b.onclick = () => {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === b));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${b.dataset.view}`));
  if (b.dataset.view === "log") renderLog();
  requestAnimationFrame(redrawAll);
});
setInterval(() => {
  $("clock").textContent = S.sim.running && S.lastTs ? `${hhmmss(S.lastTs)} sim` : new Date().toLocaleTimeString([], { hour12: false });
  $("clock").title = S.sim.running ? "Replay clock: advances 0.5 s per analysis window, at any replay speed" : "Local time";
}, 500);

// ------------------------------------------------------------------------ charts (live)
const confChart = new LineChart($("confChart"), {
  series: [], yDomain: [0, 1], yTicks: [0, 0.25, 0.5, 0.75, 1], xDomain: [-HISTORY_S, 0],
  xFmt: (v) => (v === 0 ? "now" : `${Math.round(v)}s`), yFmt: (v) => v.toFixed(2), padding: { b: 24 },
  tooltip: (xv) => liveTip(xv),
});
const anomChart = new LineChart($("anomChart"), {
  series: [], yDomain: [0, 1], yTicks: [0, 0.5, 1], xDomain: [-HISTORY_S, 0],
  xFmt: (v) => (v === 0 ? "now" : `${Math.round(v)}s`), yFmt: (v) => v.toFixed(1), padding: { b: 22 },
  tooltip: (xv) => liveTip(xv),
});
const waterfall = new Waterfall($("waterfall"), { windows: HISTORY_S * 2 });

function liveTip(xv) {
  const buf = S.buffers[S.selected] || [];
  if (!buf.length) return "";
  const now = buf[buf.length - 1].ts;
  let best = buf[0], bd = Infinity;
  for (const w of buf) { const d = Math.abs(w.ts - now - xv); if (d < bd) { bd = d; best = w; } }
  const truth = best.snr_truth == null ? "no drone" : `drone at ${best.snr_truth.toFixed(0)} dB SNR`;
  return `<div class="tt-title">${hhmmss(best.ts)} <span class="muted">(${Math.round(best.ts - now)} s)</span></div>
    <div class="tt-row"><span class="key" style="background:${css("--series-1")}"></span>P(drone)<b>${best.p_drone.toFixed(3)}</b></div>
    <div class="tt-row"><span class="key" style="background:${css("--series-7")}"></span>Site anomaly<b>${fmt(best.anomaly)}</b></div>
    <div class="tt-row">State<b>${best.state}</b></div>
    <div class="tt-row">Likely type<b>${best.drone_type || "–"}</b></div>
    <div class="tt-row">Level<b>${fmt(best.level_db, 1)} dBFS</b></div>
    ${best.background ? `<div class="tt-row">Background (truth)<b>${best.background.replace(/_/g, " ")}</b></div>` : ""}
    ${"snr_truth" in best ? `<div class="tt-row">Replay truth<b>${truth}</b></div>` : ""}`;
}

// ------------------------------------------------------------------------ websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  const conn = $("conn");
  ws.onopen = () => { conn.className = "conn ok"; conn.querySelector(".txt").textContent = "live"; };
  ws.onclose = () => { conn.className = "conn bad"; conn.querySelector(".txt").textContent = "reconnecting"; setTimeout(connect, 1500); };
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
  setInterval(() => ws.readyState === 1 && ws.send("ping"), 20000);
}

function onMessage(msg) {
  if (msg.type === "window") onWindow(msg);
  else if (msg.type === "alert_start" || msg.type === "alert_update") onAlert(msg.alert, msg.type === "alert_start");
  else if (msg.type === "config") { S.rule = msg.rule; syncRuleUI(); }
  else if (msg.type === "hello") { S.rule = msg.rule; S.sim = msg.sim; syncRuleUI(); syncSimUI(); }
  else if (msg.type === "reset") { S.alerts.clear(); Object.keys(S.buffers).forEach((k) => (S.buffers[k] = [])); waterfall.clear(); renderFeed(); renderLog(); }
}

function onWindow(w) {
  const id = w.sensor_id;
  const buf = (S.buffers[id] ||= []);
  buf.push(w);
  while (buf.length && buf[buf.length - 1].ts - buf[0].ts > HISTORY_S + 2) buf.shift();
  S.sensors[id] = Object.assign(S.sensors[id] || {}, w);
  S.windows++;
  S.lastTs = Math.max(S.lastTs || 0, w.ts);
  if (!S.selected) selectSensor(id);
  if (id === S.selected) waterfall.push(w.spec);
  S.dirty = true;
}

function onAlert(a, fresh) {
  if (!a) return;
  a._fresh = fresh;
  S.alerts.set(a.id, a);
  if (fresh) toast(a);
  renderFeedSoon();
}

// ------------------------------------------------------------------------ render loop
function frame() {
  if (S.dirty) {
    S.dirty = false;
    renderSensors();
    if (document.querySelector("#view-live.active")) drawLive();
    renderKpisLocal();
  }
  requestAnimationFrame(frame);
}

function drawLive() {
  const buf = S.buffers[S.selected] || [];
  if (!buf.length) return;
  const now = buf[buf.length - 1].ts;
  const pts = buf.map((w) => [w.ts - now, w.p_drone]);
  const bands = [];
  // replay ground-truth spans
  let run = null;
  for (const w of buf) {
    const on = w.snr_truth != null;
    if (on && !run) run = { x0: w.ts - now - 0.25 };
    if (!on && run) { run.x1 = w.ts - now - 0.25; bands.push({ ...run, color: css("--series-3"), alpha: 0.16 }); run = null; }
  }
  if (run) { run.x1 = 0.5; bands.push({ ...run, color: css("--series-3"), alpha: 0.16 }); }
  // alert spans (thin bar along the top)
  for (const a of S.alerts.values()) {
    if (a.sensor_id !== S.selected) continue;
    const end = a.status === "active" ? now : a.end_ts;
    if (end < now - HISTORY_S) continue;
    bands.push({ x0: a.start_ts - now, x1: end - now + 0.25, color: css("--status-critical"), alpha: 1, yFrac0: 0, yFrac1: 0.045 });
  }
  confChart.set({
    series: [{ name: "P(drone)", color: css("--series-1"), points: pts }],
    bands, hlines: [{ y: S.rule.threshold, label: `threshold ${S.rule.threshold.toFixed(2)}`, color: css("--text-primary") }],
  });
  anomChart.set({ series: [{ name: "Site anomaly", color: css("--series-7"), points: buf.map((w) => [w.ts - now, w.anomaly ?? null]), area: true }],
    bands: bands.filter((b) => b.alpha < 1) });
  waterfall.draw();
  const s = S.sensors[S.selected];
  $("focusTitle").textContent = S.selected;
  $("focusSub").textContent = s.title ? `${s.title} · simulated replay of held-out test audio` : "field sensor (ingest API)";
  const badges = [`<span class="badge ${s.state}">${s.state}</span>`];
  if (s.state !== "clear" && s.drone_type) badges.push(`<span class="badge neutral">${s.drone_type}</span>`);
  if (s.background) badges.push(`<span class="badge neutral">bg: ${s.background.replace(/_/g, " ")}</span>`);
  $("focusBadges").innerHTML = badges.join("");
}

function redrawAll() {
  confChart.draw(); anomChart.draw(); waterfall.draw();
  if (S.metrics) renderEval();
}

// ------------------------------------------------------------------------ sensors
function renderSensors() {
  const ids = Object.keys(S.sensors).sort();
  $("sensorCount").textContent = `${ids.length} online`;
  const list = $("sensorList");
  for (const id of ids) {
    const s = S.sensors[id];
    let el = list.querySelector(`[data-id="${id}"]`);
    if (!el) {
      el = document.createElement("div");
      el.className = "sensor"; el.dataset.id = id; el.onclick = () => selectSensor(id);
      el.innerHTML = `<div class="sensor-top"><span class="sensor-name">${id}</span><span class="badge"></span></div>
        <div class="sensor-sub"></div>
        <div class="meter-row"><span>P(drone)</span><div class="meter"><i></i><span class="thr"></span></div><b class="pv"></b></div>
        <div class="meter-row"><span>Site anomaly</span><div class="meter anom"><i></i></div><b class="av"></b></div>
        <div class="sensor-foot"><span class="lvl"></span><span class="bg"></span></div>`;
      list.appendChild(el);
    }
    el.classList.toggle("sel", id === S.selected);
    el.classList.toggle("alert", s.state === "alert");
    const b = el.querySelector(".badge"); b.className = `badge ${s.state}`; b.textContent = s.state;
    el.querySelector(".sensor-sub").textContent = s.title || "field sensor";
    el.querySelector(".meter i").style.width = `${(s.p_drone * 100).toFixed(1)}%`;
    el.querySelector(".thr").style.left = `calc(${S.rule.threshold * 100}% - 1px)`;
    el.querySelector(".pv").textContent = s.p_drone.toFixed(2);
    el.querySelector(".meter.anom i").style.width = `${((s.anomaly || 0) * 100).toFixed(1)}%`;
    el.querySelector(".av").textContent = fmt(s.anomaly);
    el.querySelector(".lvl").textContent = `${fmt(s.level_db, 1)} dBFS`;
    el.querySelector(".bg").textContent = s.state !== "clear" && s.drone_type ? `type: ${s.drone_type}` : (s.background ? s.background.replace(/_/g, " ") : "");
  }
}

function selectSensor(id) {
  S.selected = id;
  refillWaterfall();
  S.dirty = true;
}

function refillWaterfall() {
  waterfall.clear();
  for (const w of S.buffers[S.selected] || []) waterfall.push(w.spec);
}

// ------------------------------------------------------------------------ KPIs
function renderKpisLocal() {
  const all = [...S.alerts.values()];
  const active = all.filter((a) => a.status === "active");
  $("kActive").textContent = active.length;
  $("kActiveFoot").textContent = active.length ? active.map((a) => a.sensor_id).join(", ") : "all sectors clear";
  document.querySelector(".hero-kpi").classList.toggle("hot", active.length > 0);
  $("kTotal").textContent = all.length;
  $("kAcked").textContent = `${all.filter((a) => a.acked).length} acknowledged`;
  const tru = all.filter((a) => a.truth === "drone").length, fal = all.filter((a) => a.truth === "clutter").length;
  $("kTrue").textContent = tru;
  $("kFalse").textContent = fal;
  const sensorHours = (S.statsWindows || 0) * 0.5 / 3600;
  $("kFaRate").textContent = sensorHours > 0.02 ? `${(fal / sensorHours).toFixed(1)} per sensor-hour` : "– per sensor-hour";
  $("kWindows").textContent = (S.statsWindows || S.windows).toLocaleString();
}

async function pollStats() {
  try {
    const st = await api("/api/stats");
    S.statsWindows = st.windows;
    renderKpisLocal();
  } catch (e) { /* offline */ }
}

// ------------------------------------------------------------------------ alert feed
let feedTimer = null;
function renderFeedSoon() { if (!feedTimer) feedTimer = setTimeout(() => { feedTimer = null; renderFeed(); renderKpisLocal(); if (document.querySelector("#view-log.active")) renderLog(); }, 250); }

function truthBadge(a) {
  if (a.truth === "drone") return `<span class="badge truth-drone" title="Replay ground truth">true alert</span>`;
  if (a.truth === "clutter") return `<span class="badge truth-clutter" title="Replay ground truth">false alert</span>`;
  return "";
}

function renderFeed() {
  const list = [...S.alerts.values()].sort((a, b) => b.start_ts - a.start_ts).slice(0, 40);
  $("feedCount").textContent = list.length ? `${S.alerts.size} total` : "";
  if (!list.length) { $("feed").innerHTML = `<div class="empty">No alerts yet</div>`; return; }
  $("feed").innerHTML = list.map((a) => {
    const dur = Math.max(0, (a.end_ts || a.start_ts) - a.start_ts);
    return `<div class="alert-card ${a.status} ${a.acked ? "acked" : ""} ${a._fresh ? "fresh" : ""}">
      <div class="ac-top"><span class="ac-sensor">${a.sensor_id}</span>
        <span class="badge ${a.status === "active" ? "alert" : "neutral"}">${a.status === "active" ? "active" : "cleared"}</span></div>
      <div class="ac-time">${hhmmss(a.start_ts)} · #${a.id} · rule ${a.rule || ""} @ ${fmt(a.threshold)}</div>
      <div class="ac-body">
        <div>Peak conf.<b>${fmt(a.peak_conf)}</b></div>
        <div>Type<b>${a.drone_type || "–"}${a.type_conf ? ` <span class="muted">${pct(a.type_conf)}</span>` : ""}</b></div>
        <div>Duration<b>${dur.toFixed(0)} s</b></div>
      </div>
      <div class="ac-foot">${truthBadge(a) || "<span></span>"}
        ${a.acked ? `<span class="muted tiny">ack by ${a.ack_by}</span>` : `<button class="btn small" data-ack="${a.id}">Acknowledge</button>`}</div>
    </div>`;
  }).join("");
  for (const a of list) a._fresh = false;
}

document.addEventListener("click", async (e) => {
  const id = e.target?.dataset?.ack;
  if (!id) return;
  e.target.disabled = true;
  const a = await api(`/api/alerts/${id}/ack`, { method: "POST", body: JSON.stringify({ operator: "operator-1" }) });
  S.alerts.set(a.id, a); renderFeed(); renderLog(); renderKpisLocal();
});

function toast(a) {
  const el = document.createElement("div");
  el.className = "toast";
  el.innerHTML = `▲ Alert on <b>${a.sensor_id}</b>, P(drone) ${fmt(a.peak_conf)}${a.drone_type ? `, likely ${a.drone_type}` : ""}`;
  $("toasts").appendChild(el);
  while ($("toasts").children.length > 2) $("toasts").firstElementChild.remove();
  setTimeout(() => el.remove(), 5000);
}

// ------------------------------------------------------------------------ alert rule
const thr = $("thr");
thr.oninput = () => { $("thrVal").textContent = (+thr.value).toFixed(2); updateExpect(+thr.value, S.rule.n, S.rule.m); };
thr.onchange = () => pushRule({ threshold: +thr.value });
document.querySelectorAll("[data-step]").forEach((b) => b.onclick = (e) => {
  e.preventDefault();
  const [k, d] = b.dataset.step.split(",");
  const v = Math.max(1, Math.min(12, S.rule[k] + +d));
  const next = { ...S.rule, [k]: v };
  if (next.n > next.m) { if (k === "n") next.m = next.n; else next.n = next.m; }
  pushRule(next);
});
$("ruleReset").onclick = () => S.tuned && pushRule(S.tuned);

async function pushRule(r) {
  S.rule = await api("/api/config", { method: "PUT", body: JSON.stringify(r) });
  syncRuleUI();
}

function syncRuleUI() {
  thr.value = S.rule.threshold;
  $("thrVal").textContent = (+S.rule.threshold).toFixed(2);
  $("nVal").textContent = S.rule.n; $("mVal").textContent = S.rule.m;
  updateExpect(S.rule.threshold, S.rule.n, S.rule.m);
  S.dirty = true;
  if (S.metrics) drawTradeoff();
}

function updateExpect(t, n, m) {
  const rows = S.metrics?.stream?.tradeoff;
  if (!rows) return;
  let cand = rows.filter((r) => r.n === n && r.m === m);
  let note = "";
  if (!cand.length) {
    const rules = [...new Set(rows.map((r) => `${r.n},${r.m}`))].map((s) => s.split(",").map(Number));
    const [nn, mm] = rules.sort((a, b) => Math.abs(a[1] - m) + Math.abs(a[0] - n) - (Math.abs(b[1] - m) + Math.abs(b[0] - n)))[0];
    cand = rows.filter((r) => r.n === nn && r.m === mm);
    note = `${n}-of-${m} was not evaluated offline; showing nearest rule ${nn}-of-${mm}. `;
  }
  const r = cand.reduce((a, b) => (Math.abs(b.threshold - t) < Math.abs(a.threshold - t) ? b : a));
  $("eDet").textContent = pct(r.detection_rate);
  $("eFa").textContent = r.false_alerts_per_hour.toFixed(1);
  $("eLat").textContent = r.mean_latency_s == null ? "–" : `${r.mean_latency_s.toFixed(0)} s`;
  const h = S.metrics.stream.drone_free_hours;
  $("expectNote").textContent = `${note}From ${h.toFixed(1)} h of drone-free test audio and ${S.metrics.stream.per_scenario.reduce((a, s) => a + s.passes, 0)} drone passes. Latency counted from the start of each approach (−25 dB).`;
}

// ------------------------------------------------------------------------ sim controls
$("simToggle").onclick = async () => {
  S.sim = await api(S.sim.running ? "/api/sim/stop" : "/api/sim/start", { method: "POST", body: "{}" });
  syncSimUI();
};
document.querySelectorAll("#speedSeg button").forEach((b) => b.onclick = async () => {
  S.sim = await api("/api/sim/speed", { method: "POST", body: JSON.stringify({ speed: +b.dataset.speed }) });
  syncSimUI();
});
function syncSimUI() {
  $("simToggle").textContent = S.sim.running ? "❚❚" : "▶";
  $("simToggle").setAttribute("aria-label", S.sim.running ? "Pause replay" : "Start replay");
  document.querySelectorAll("#speedSeg button").forEach((b) => b.classList.toggle("on", +b.dataset.speed === S.sim.speed));
  $("brandSub").textContent = S.sim.running ? `Perimeter sensor network · replaying held-out test scenarios at ${S.sim.speed}×` : "Perimeter sensor network · replay paused";
}

// ------------------------------------------------------------------------ alert log
function renderLog() {
  const fs = $("fSensor").value, ft = $("fTruth").value, fa = $("fAck").value;
  const sensors = [...new Set([...S.alerts.values()].map((a) => a.sensor_id))].sort();
  const sel = $("fSensor");
  if (sel.options.length - 1 !== sensors.length) sel.innerHTML = `<option value="">All sensors</option>` + sensors.map((s) => `<option ${s === fs ? "selected" : ""}>${s}</option>`).join("");
  const rows = [...S.alerts.values()].filter((a) => (!fs || a.sensor_id === fs) && (!ft || a.truth === ft) && (fa === "" || String(a.acked) === fa))
    .sort((a, b) => b.id - a.id);
  $("logTable").innerHTML = `<table><thead><tr><th>#</th><th>Sensor</th><th>Start</th><th class="num">Duration</th><th class="num">Peak P(drone)</th><th class="num">Mean</th>
    <th>Type</th><th class="num">Peak anomaly</th><th>Rule</th><th>Status</th><th>Truth (replay)</th><th>Background at onset</th><th>Ack</th></tr></thead><tbody>` +
    (rows.length ? rows.map((a) => `<tr><td>${a.id}</td><td>${a.sensor_id}</td><td>${hhmmss(a.start_ts)}</td>
      <td class="num">${((a.end_ts || a.start_ts) - a.start_ts).toFixed(0)} s</td><td class="num">${fmt(a.peak_conf, 3)}</td><td class="num">${fmt(a.mean_conf, 3)}</td>
      <td>${a.drone_type || "–"}</td><td class="num">${fmt(a.peak_anomaly)}</td><td>${a.rule} @ ${fmt(a.threshold)}</td><td>${a.status}</td><td>${truthBadge(a) || "–"}</td>
      <td>${(a.background || "–").replace(/_/g, " ")}</td>
      <td>${a.acked ? `${a.ack_by}` : `<button class="btn small" data-ack="${a.id}">Ack</button>`}</td></tr>`).join("")
      : `<tr><td colspan="13" class="muted">No alerts match</td></tr>`) + "</tbody></table>";
}
["fSensor", "fTruth", "fAck"].forEach((id) => ($(id).onchange = renderLog));
$("resetBtn").onclick = async () => { if (confirm("Clear all detections and alerts for this session?")) await api("/api/reset", { method: "POST" }); };

// ======================================================================== EVALUATION
const MODEL_ORDER = ["lgbm_multi", "lgbm_clean", "logreg_multi"];
const modelColor = (k) => css(`--series-${MODEL_ORDER.indexOf(k) + 1}`);
let evalCharts = null;
let snrMetric = "auc";

function legend(el, items) {
  $(el).innerHTML = items.map((i) => `<span><i class="${i.kind || "k-line"}" style="background:${i.color}"></i>${i.name}</span>`).join("");
}

function table(id, head, rows) {
  $(`table-${id}`).innerHTML = `<table><thead><tr>${head.map((h, i) => `<th class="${i ? "num" : ""}">${h}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((r) => `<tr>${r.map((c, i) => `<td class="${i ? "num" : ""}">${c}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}

document.querySelectorAll("[data-table]").forEach((b) => b.onclick = () => {
  const el = $(`table-${b.dataset.table}`);
  el.hidden = !el.hidden;
  b.textContent = el.hidden ? "Table" : "Hide table";
});
document.querySelectorAll("#snrMetric button").forEach((b) => b.onclick = () => {
  snrMetric = b.dataset.m;
  document.querySelectorAll("#snrMetric button").forEach((x) => x.classList.toggle("on", x === b));
  drawSnr();
});

function initEvalCharts() {
  const m = S.metrics;
  evalCharts = {
    snr: new LineChart($("snrChart"), { series: [], xType: "cat", yDomain: [0, 1], xLabel: "test SNR (dB)", padding: { b: 38, r: 104 }, endLabels: true }),
    ch: new HBarChart($("chChart"), { data: null, series: [], padding: { l: 236 }, max: 1, xFmt: (v) => v.toFixed(2) }),
    to: new LineChart($("tradeoffChart"), { series: [], xType: "log", padding: { b: 38, l: 48 }, yDomain: [0, 1.02], yTicks: [0, 0.25, 0.5, 0.75, 1],
      xLabel: "false alerts per hour (log; 0 plotted at 0.1)", yFmt: (v) => pct(v), xFmt: (v) => (v >= 1 ? v : v.toString()) }),
    roc: new LineChart($("rocChart"), { series: [], xType: "log", xDomain: [0.001, 1], yDomain: [0, 1.0], padding: { b: 38 },
      xLabel: "false-positive rate (log)", yFmt: (v) => v.toFixed(2), xFmt: (v) => (v < 0.01 ? v.toExponential(0) : v) }),
    cal: new LineChart($("calChart"), { series: [], xDomain: [0, 1], yDomain: [0, 1], padding: { b: 38 }, xLabel: "predicted P(drone)", yFmt: (v) => v.toFixed(2), xFmt: (v) => v.toFixed(1) }),
    hn: new HBarChart($("hnChart"), { data: null, series: [], padding: { l: 128 }, xFmt: (v) => pct(v) }),
    band: new BandChart($("bandChart"), { data: null, yFmt: (v) => pct(v) }),
    type: new LineChart($("typeChart"), { series: [], xType: "cat", yDomain: [0.4, 1], padding: { b: 38 }, xLabel: "test SNR (dB)", yFmt: (v) => pct(v) }),
  };
  renderEval();
}

function renderEval() {
  const m = S.metrics;
  if (!evalCharts) return;
  const op = m.operating_point;
  const sweepM = m.snr_sweep.lgbm_multi;
  const at = (lbl) => sweepM.find((r) => r.label === lbl);
  $("evalMeta").textContent = `Run ${new Date(m.generated_at).toLocaleString()} on ${m.runtime.host}${m.runtime.quick ? " (quick mode)" : ""} · ` +
    `${m.dataset.n_features} scipy features · ${m.dataset.train_windows_multi.toLocaleString()} training windows · split: ${m.dataset.split_policy}`;
  const tiles = [
    ["ROC AUC, clean", at("clean").auc.toFixed(3), "noise-augmented LightGBM"],
    ["ROC AUC at 0 dB", at("+0").auc.toFixed(3), `clean-trained: ${m.snr_sweep.lgbm_clean.find((r) => r.label === "+0").auc.toFixed(3)}`],
    ["Drone passes detected", pct(op.detection_rate), `rule ${op.n}-of-${op.m} @ ${op.threshold.toFixed(2)}, picked on validation`],
    ["False alerts per hour", op.false_alerts_per_hour.toFixed(1), `vs ${op.raw_window_fp_per_hour.toFixed(0)}/h raw window hits`],
    ["Compute per window", `${(m.timing.feature_ms_per_window + m.timing.inference_ms_per_window).toFixed(1)} ms`, "features + 3 models, 1 CPU core"],
  ];
  $("evalKpis").innerHTML = tiles.map(([l, v, f], i) => `<div class="kpi${i === 2 ? " hero-kpi" : ""}"><div class="kpi-label">${l}</div><div class="kpi-value">${v}</div><div class="kpi-foot">${f}</div></div>`).join("");
  drawSnr(); drawTradeoff(); drawRoc(); drawCal(); drawHn(); drawBands(); drawType(); drawChannel(); drawScenarios(); drawMethod();
}

function drawSnr() {
  const m = S.metrics; const cats = m.snr_sweep.lgbm_multi.map((r) => r.label);
  const series = MODEL_ORDER.filter((k) => m.snr_sweep[k]).map((k) => ({
    name: m.models[k], short: { lgbm_multi: "Augmented", lgbm_clean: "Clean-trained", logreg_multi: "LogReg" }[k],
    color: modelColor(k), marker: true, points: m.snr_sweep[k].map((r, i) => [i, r[snrMetric]]),
  }));
  const lo = snrMetric === "auc" ? 0.5 : 0;
  const hi = snrMetric === "fpr" ? Math.max(0.1, ...series.flatMap((s) => s.points.map((p) => p[1]))) * 1.1 : 1;
  evalCharts.snr.set({ series, xCats: cats, yDomain: [lo, hi], yTicks: null, yFmt: (v) => (snrMetric === "auc" ? v.toFixed(2) : pct(v)) });
  legend("snrLegend", series.map((s) => ({ name: s.name, color: s.color })));
  table("snr", ["SNR", ...series.map((s) => s.short)], cats.map((c, i) => [c, ...MODEL_ORDER.filter((k) => m.snr_sweep[k]).map((k) => {
    const v = m.snr_sweep[k][i][snrMetric]; return snrMetric === "auc" ? v.toFixed(3) : pct(v, 1);
  })]));
}

function drawTradeoff() {
  const m = S.metrics; if (!m || !evalCharts) return;
  const rows = m.stream.tradeoff;
  const rules = [...new Set(rows.map((r) => `${r.n}-of-${r.m}`))];
  const series = rules.map((rule, i) => ({
    name: rule === "1-of-1" ? "1 of 1 (no debounce)" : `${rule.replace("-of-", " of ")} windows`, color: css(`--series-${i + 1}`), marker: true,
    points: rows.filter((r) => `${r.n}-of-${r.m}` === rule).map((r) => [Math.max(r.false_alerts_per_hour, 0.1), r.detection_rate, r]),
  }));
  const cur = rows.filter((r) => r.n === S.rule.n && r.m === S.rule.m);
  const markers = [];
  if (cur.length) {
    const r = cur.reduce((a, b) => (Math.abs(b.threshold - S.rule.threshold) < Math.abs(a.threshold - S.rule.threshold) ? b : a));
    markers.push({ x: Math.max(r.false_alerts_per_hour, 0.1), y: r.detection_rate, color: css("--text-primary"), shape: "diamond" });
  }
  const maxX = Math.max(...rows.map((r) => r.false_alerts_per_hour), 10);
  evalCharts.to.set({ series, markers, xDomain: [0.1, 10 ** Math.ceil(Math.log10(maxX))],
    tooltip: (xv, rs) => {
      const r = rs.map((x) => x.pt[2]).filter(Boolean)[0];
      return `<div class="tt-title">False alerts ≈ ${xv < 0.11 ? "0" : xv.toFixed(1)}/h</div>` + rs.map((x) =>
        `<div class="tt-row"><span class="key" style="background:${x.s.color}"></span>${x.s.name} @ ${x.pt[2].threshold.toFixed(2)}<b>${pct(x.pt[1])}</b></div>`).join("");
    } });
  legend("toLegend", [...series.map((s) => ({ name: s.name, color: s.color })), { name: "current rule", color: css("--text-primary"), kind: "k-dot" }]);
  table("tradeoff", ["Rule", "Threshold", "Detected", "False alerts/h", "Raw hits/h", "Latency"],
    rows.map((r) => [`${r.n}-of-${r.m}`, r.threshold.toFixed(2), pct(r.detection_rate), r.false_alerts_per_hour.toFixed(1), r.raw_window_fp_per_hour.toFixed(0), r.mean_latency_s == null ? "–" : `${r.mean_latency_s.toFixed(1)} s`]));
}

function drawRoc() {
  const m = S.metrics;
  const keys = Object.keys(m.roc);
  const palette = [1, 3, 4, 7].map((i) => css(`--series-${i}`));
  let k = 0;
  const series = keys.map((key) => {
    const r = m.roc[key];
    const clean = key.startsWith("clean-trained");
    return { name: key === "clean" ? "no added noise" : key, color: clean ? css("--series-2") : palette[k++ % 4], dash: clean ? [6, 4] : [],
      points: r.fpr.map((f, i) => [Math.max(f, 0.001), r.tpr[i]]).filter((p) => p[0] >= 0.001) };
  });
  evalCharts.roc.set({ series });
  legend("rocLegend", series.map((s) => ({ name: s.name, color: s.color, kind: s.dash.length ? "k-line dashed" : "k-line" })));
  const grid = [0.001, 0.01, 0.05, 0.1];
  table("roc", ["Curve", ...grid.map((g) => `TPR @ FPR ${g}`)], series.map((s) => [s.name, ...grid.map((g) => {
    let best = s.points[0]; for (const p of s.points) if (Math.abs(Math.log(p[0] / g)) < Math.abs(Math.log(best[0] / g))) best = p; return best[1].toFixed(3);
  })]));
}

function drawCal() {
  const c = S.metrics.calibration;
  const series = [
    { name: "perfect calibration", color: css("--axis"), width: 1, points: [[0, 0], [1, 1]] },
    { name: `raw score (ECE ${c.raw.ece.toFixed(3)})`, color: css("--series-2"), marker: true, points: c.raw.bins.map((b) => [b.confidence, b.observed]) },
    { name: `Platt-calibrated (ECE ${c.calibrated.ece.toFixed(3)})`, color: css("--series-1"), marker: true, points: c.calibrated.bins.map((b) => [b.confidence, b.observed]) },
  ];
  evalCharts.cal.set({ series });
  legend("calLegend", series.slice(1).map((s) => ({ name: s.name, color: s.color })));
  table("calib", ["Bin", "Raw: conf → observed (n)", "Calibrated: conf → observed (n)"], c.calibrated.bins.map((b, i) => {
    const r = c.raw.bins[i];
    return [`${b.bin_lo.toFixed(1)}–${b.bin_hi.toFixed(1)}`, r ? `${r.confidence.toFixed(2)} → ${r.observed.toFixed(2)} (${r.count})` : "–", `${b.confidence.toFixed(2)} → ${b.observed.toFixed(2)} (${b.count})`];
  }));
}

function drawHn() {
  const rows = S.metrics.hard_negatives.slice(0, 12);
  const series = [{ name: "noise-augmented", color: modelColor("lgbm_multi") }, { name: "clean-trained", color: modelColor("lgbm_clean") }];
  evalCharts.hn.set({ series, data: rows.map((r) => ({ label: r.category.replace(/_/g, " "), values: [r.fp_rate_multi, r.fp_rate_clean], r })),
    tooltip: (d) => `<div class="tt-title">${d.label} <span class="muted">(${d.r.n} clips)</span></div>` +
      series.map((s, j) => `<div class="tt-row"><span class="key" style="background:${s.color}"></span>${s.name}<b>${pct(d.values[j], 1)}</b></div>`).join("") +
      `<div class="tt-row">mean P(drone), augmented<b>${d.r.mean_p_multi.toFixed(2)}</b></div>` });
  legend("hnLegend", series.map((s) => ({ ...s, kind: "k-sq" })));
  table("hn", ["Class", "Clips", "FP rate (augmented)", "FP rate (clean-trained)", "Mean P(drone)"],
    S.metrics.hard_negatives.map((r) => [r.category.replace(/_/g, " "), r.n, pct(r.fp_rate_multi, 1), pct(r.fp_rate_clean, 1), r.mean_p_multi.toFixed(3)]));
}

function drawBands() {
  const imp = S.metrics.importance;
  evalCharts.band.set({ data: imp.bands.map((b) => ({ x0: b.lo_hz, x1: b.hi_hz, value: b.importance })) });
  const names = { band: "band energies", spec: "spectral shape", wave: "waveform", dyn: "dynamics", mod: "envelope modulation", harm: "harmonics / tonality", cep: "cepstrum" };
  $("featGroups").innerHTML = Object.entries(imp.groups).sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `<span class="chip">${names[k] || k} <b>${pct(v)}</b></span>`).join("") +
    `<span class="chip">top feature <b>${imp.top[0].feature}</b></span>`;
  table("bands", ["Band (Hz)", "Share of gain"], imp.bands.map((b) => [`${Math.round(b.lo_hz)}–${Math.round(b.hi_hz)}`, pct(b.importance, 1)]));
}

function drawChannel() {
  const rows = S.metrics.channel_shift;
  if (!rows) { $("chCard").hidden = true; return; }
  const conds = [...new Set(rows.map((r) => r.condition))];
  const get = (c, snr, k) => rows.find((r) => r.condition === c && r.snr === snr)?.[k];
  const series = [
    { name: "augmented, clean audio", color: css("--series-1") },
    { name: "augmented, 0 dB noise", color: css("--series-3") },
    { name: "clean-trained, 0 dB noise", color: css("--series-2") },
  ];
  evalCharts.ch.set({ series, data: conds.map((c) => ({ label: c, values: [get(c, "clean", "auc_lgbm_multi"), get(c, "+0", "auc_lgbm_multi"), get(c, "+0", "auc_lgbm_clean")] })),
    tooltip: (d) => `<div class="tt-title">${d.label}</div>` + series.map((s, j) => `<div class="tt-row"><span class="key" style="background:${s.color}"></span>${s.name}<b>${fmt(d.values[j], 3)}</b></div>`).join("") });
  legend("chLegend", series.map((s) => ({ ...s, kind: "k-sq" })));
  table("ch", ["Channel", "Augmented, clean", "Augmented, 0 dB", "Clean-trained, clean", "Clean-trained, 0 dB"],
    conds.map((c) => [c, fmt(get(c, "clean", "auc_lgbm_multi"), 3), fmt(get(c, "+0", "auc_lgbm_multi"), 3), fmt(get(c, "clean", "auc_lgbm_clean"), 3), fmt(get(c, "+0", "auc_lgbm_clean"), 3)]));
}

function drawType() {
  const t = S.metrics.type_sweep;
  evalCharts.type.set({ series: [{ name: "accuracy", color: css("--series-1"), marker: true, points: t.map((r, i) => [i, r.accuracy]) }],
    xCats: t.map((r) => r.label), hlines: [{ y: 0.5, label: "chance", color: css("--axis") }] });
  table("type", ["SNR", "Accuracy"], t.map((r) => [r.label, pct(r.accuracy, 1)]));
}

function drawScenarios() {
  const m = S.metrics;
  const an = Object.fromEntries((m.anomaly?.per_scenario || []).map((a) => [a.key, a]));
  const rows = m.stream.per_scenario;
  $("scenNote").textContent = `Rule ${m.operating_point.n}-of-${m.operating_point.m} at ${m.operating_point.threshold.toFixed(2)}, chosen on separate validation streams to maximise detection with ≤ ${m.stream.fa_budget_per_hour} false alerts/h. ` +
    `Anomaly AUC compares the label-free site baseline with the supervised detector on audible drone windows (SNR ≥ −10 dB).`;
  $("scenTable").innerHTML = `<table><thead><tr><th>Scenario</th><th>Sensor</th><th class="num">Passes detected</th><th class="num">False alerts</th><th class="num">Mean latency</th>
    <th class="num">Window TPR</th><th class="num">Detector AUC</th><th class="num">Site-anomaly AUC</th></tr></thead><tbody>` +
    rows.map((r) => `<tr><td>${r.title}</td><td>${r.sensor}</td><td class="num">${r.detected} / ${r.passes}</td><td class="num">${r.false_alerts}</td>
      <td class="num">${r.mean_latency_s == null ? "–" : r.mean_latency_s.toFixed(1) + " s"}</td><td class="num">${pct(r.window_tpr)}</td>
      <td class="num">${an[r.key] ? an[r.key].auc_detector.toFixed(3) : "–"}</td><td class="num">${an[r.key] ? an[r.key].auc_anomaly.toFixed(3) : "–"}</td></tr>`).join("") + "</tbody></table>";
}

function drawMethod() {
  const m = S.metrics; const d = m.dataset;
  $("methodBody").innerHTML = `
    <div><h4>Data</h4><ul>
      <li>Drone: ${d.sources[0]} (Parrot Bebop / Mambo, 1 s @ 16 kHz)</li>
      <li>Background & noise: ESC-50 (${d.sources[1]}), 50 classes</li>
      <li>Split: ${d.split_policy}</li>
      <li>Clips: ${Object.entries(d.counts).map(([k, v]) => `${k.replace("_", " ")} ${v}`).join(", ")}</li></ul></div>
    <div><h4>Signal processing</h4><ul>
      <li>scipy.signal.stft (64 ms Hann, 16 ms hop), scipy.fft for modulation &amp; harmonic autocorrelation, DCT cepstrum</li>
      <li>${d.n_features} gain-invariant features: 24 log-band energies, spectral shape, harmonic comb, envelope modulation</li>
      <li>Noise injected at controlled SNR from a held-out noise bank; training SNR uniform in −15…+20 dB</li></ul></div>
    <div><h4>Decision & alerting</h4><ul>
      <li>LightGBM + Platt calibration (validation split); Bebop/Mambo second stage</li>
      <li>N-of-M debounce with hysteresis, tuned on validation streams under a ${m.stream.fa_budget_per_hour}/h false-alert budget</li>
      <li>Site anomaly: rolling median/MAD baseline per sensor, label-free fallback</li>
      <li>Ground truth in this UI comes from the simulated replay, not from the model</li></ul></div>
    <div class="span3"><h4>Shortcut found and removed</h4><p>An early model leaned on relative energy below 100 Hz: the drone recordings carry about half their energy there (recording-chain rumble), the ESC-50 background does not. In an early quick-mode run, a 200 Hz high-pass on test audio dropped that model's AUC from 0.99 to 0.85. The pipeline now high-passes every window at 100 Hz (a standard wind-rumble filter on field sensors) and randomises the channel response during training; the channel-shift card above tracks this.</p></div>`;
}

// ------------------------------------------------------------------------ boot
async function boot() {
  try {
    const cfg = await api("/api/config");
    S.rule = cfg.rule; S.sim = cfg.sim;
  } catch (e) { /* backend offline */ }
  try {
    S.metrics = await api("/api/metrics");
    const op = S.metrics.operating_point;
    S.tuned = { threshold: op.threshold, n: op.n, m: op.m };
    initEvalCharts();
  } catch (e) { $("evalMeta").textContent = "No metrics yet: run `python -m cuas.pipeline` (or the Kaggle notebook) to generate reports/metrics.json."; }
  syncRuleUI(); syncSimUI();
  try {
    const recent = await api("/api/recent?limit=240");
    for (const [id, ws] of Object.entries(recent)) for (const w of ws) onWindow(w);
    for (const a of await api("/api/alerts?limit=500")) S.alerts.set(a.id, a);
    renderFeed();
  } catch (e) { /* ignore */ }
  connect();
  pollStats(); setInterval(pollStats, 3000);
  requestAnimationFrame(frame);
}
boot();
