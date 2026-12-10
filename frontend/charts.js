// Minimal canvas chart kit: line / step charts with crosshair tooltips, grouped horizontal
// bars, columns. Colors come from CSS custom properties so light/dark themes just work.
// Specs follow the dashboard's data-viz rules: 2px lines, >=8px markers with a surface ring,
// hairline solid grid, 4px rounded bar ends square at the baseline, text in ink tokens.

export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const SERIES = () => [1, 2, 3, 4, 5, 6, 7, 8].map((i) => css(`--series-${i}`));

const tooltip = (() => {
  let el;
  return {
    show(html, x, y) {
      if (!el) {
        el = document.createElement("div");
        el.className = "viz-tooltip";
        document.body.appendChild(el);
      }
      el.innerHTML = html;
      el.style.display = "block";
      const r = el.getBoundingClientRect();
      let left = x + 14, top = y + 14;
      if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
      if (top + r.height > window.innerHeight - 8) top = y - r.height - 14;
      el.style.left = `${left}px`;
      el.style.top = `${top}px`;
    },
    hide() { if (el) el.style.display = "none"; },
  };
})();
export { tooltip };

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? "–" : (+v).toFixed(d));
export { fmt };

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function roundRectPath(ctx, x, y, w, h, r, sides) {
  // sides: which end is rounded: 'right' (horizontal bar) or 'top' (column)
  r = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
  ctx.beginPath();
  if (sides === "right") {
    ctx.moveTo(x, y);
    ctx.lineTo(x + w - r, y);
    ctx.arcTo(x + w, y, x + w, y + r, r);
    ctx.lineTo(x + w, y + h - r);
    ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
    ctx.lineTo(x, y + h);
  } else {
    ctx.moveTo(x, y + h);
    ctx.lineTo(x, y + r);
    ctx.arcTo(x, y, x + r, y, r);
    ctx.lineTo(x + w - r, y);
    ctx.arcTo(x + w, y, x + w, y + r, r);
    ctx.lineTo(x + w, y + h);
  }
  ctx.closePath();
}

// --------------------------------------------------------------------------------------
// Line chart
// opts: { series:[{name,color,points:[[x,y]...], width, marker, dash}], xType:'num'|'cat'|'log'|'time',
//         xCats, xDomain, yDomain, yTicks, xLabel, yLabel, xFmt, yFmt, hlines:[{y,label,color}],
//         bands:[{x0,x1,color,alpha,label, yFrac0, yFrac1}], tooltip:(xVal, rows)=>html,
//         padding:{l,r,t,b}, markers:[{x,y,color,label,shape}], endLabels:bool }
// --------------------------------------------------------------------------------------
export class LineChart {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.opts = opts;
    this.hoverX = null;
    canvas.addEventListener("mousemove", (e) => this._hover(e));
    canvas.addEventListener("mouseleave", () => { this.hoverX = null; tooltip.hide(); this.draw(); });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  set(opts) { Object.assign(this.opts, opts); this.draw(); }

  _scales(w, h) {
    const o = this.opts;
    const p = Object.assign({ l: 44, r: 16, t: 10, b: 30 }, o.padding || {});
    const all = o.series.flatMap((s) => s.points);
    let [x0, x1] = o.xDomain || [Math.min(...all.map((d) => d[0])), Math.max(...all.map((d) => d[0]))];
    if (o.xType === "cat") { x0 = 0; x1 = (o.xCats || []).length - 1; }
    let [y0, y1] = o.yDomain || [Math.min(0, ...all.map((d) => d[1])), Math.max(...all.map((d) => d[1]))];
    if (!(isFinite(x0) && isFinite(x1))) { x0 = 0; x1 = 1; }
    if (x0 === x1) x1 = x0 + 1;
    if (y0 === y1) y1 = y0 + 1;
    const lx = (v) => (o.xType === "log" ? Math.log10(Math.max(v, 1e-9)) : v);
    const X = (v) => p.l + ((lx(v) - lx(x0)) / (lx(x1) - lx(x0) || 1)) * (w - p.l - p.r);
    const Y = (v) => p.t + (1 - (v - y0) / (y1 - y0)) * (h - p.t - p.b);
    const Xinv = (px) => {
      const f = (px - p.l) / (w - p.l - p.r);
      const v = lx(x0) + f * (lx(x1) - lx(x0));
      return o.xType === "log" ? 10 ** v : v;
    };
    return { p, x0, x1, y0, y1, X, Y, Xinv };
  }

  draw() {
    const o = this.opts;
    if (!o.series) return;
    const { ctx, w, h } = setupCanvas(this.canvas);
    if (w < 10 || h < 10) return;
    const S = this._scales(w, h);
    const { p, X, Y } = S;
    const ink2 = css("--text-secondary"), grid = css("--grid"), axis = css("--axis"), surface = css("--surface-1");
    ctx.font = `11px ${css("--font")}`;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    // bands (behind everything)
    for (const b of o.bands || []) {
      const xa = Math.max(X(b.x0), p.l), xb = Math.min(X(b.x1), w - p.r);
      if (xb <= xa) continue;
      const ya = p.t + (b.yFrac0 ?? 0) * (h - p.t - p.b), yb = p.t + (b.yFrac1 ?? 1) * (h - p.t - p.b);
      ctx.globalAlpha = b.alpha ?? 0.12;
      ctx.fillStyle = b.color;
      ctx.fillRect(xa, ya, xb - xa, yb - ya);
      ctx.globalAlpha = 1;
    }

    // grid + y ticks
    const yt = o.yTicks || niceTicks(S.y0, S.y1, Math.max(2, Math.floor((h - p.t - p.b) / 34)));
    ctx.strokeStyle = grid; ctx.lineWidth = 1; ctx.fillStyle = ink2; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const v of yt) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(p.l, y); ctx.lineTo(w - p.r, y); ctx.stroke();
      ctx.fillText((o.yFmt || ((d) => d))(v), p.l - 6, y);
    }
    // x ticks
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    let xt;
    if (o.xType === "cat") xt = o.xCats.map((_, i) => i);
    else if (o.xType === "log") {
      xt = [];
      for (let e = Math.floor(Math.log10(S.x0)); e <= Math.ceil(Math.log10(S.x1)); e++) {
        const v = 10 ** e; if (v >= S.x0 * 0.999 && v <= S.x1 * 1.001) xt.push(v);
      }
    } else xt = o.xTicks || niceTicks(S.x0, S.x1, Math.max(2, Math.floor((w - p.l - p.r) / 70)));
    const xf = o.xFmt || ((v) => (o.xType === "cat" ? o.xCats[v] : v));
    let lastRight = -Infinity;
    for (const v of xt) {
      const x = X(v);
      const label = String(xf(v));
      const tw = ctx.measureText(label).width;
      if (x - tw / 2 < lastRight + 6) continue;      // skip colliding tick labels
      ctx.fillText(label, x, h - p.b + 6);
      lastRight = x + tw / 2;
    }
    // baseline / axis
    ctx.strokeStyle = axis;
    ctx.beginPath(); ctx.moveTo(p.l, Math.round(h - p.b) + 0.5); ctx.lineTo(w - p.r, Math.round(h - p.b) + 0.5); ctx.stroke();
    if (o.xLabel) { ctx.fillStyle = ink2; ctx.textAlign = "center"; ctx.fillText(o.xLabel, p.l + (w - p.l - p.r) / 2, h - 14); }
    if (o.yLabel) {
      ctx.save(); ctx.translate(11, p.t + (h - p.t - p.b) / 2); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillStyle = ink2; ctx.fillText(o.yLabel, 0, 0); ctx.restore();
    }

    // reference lines
    for (const hl of o.hlines || []) {
      const y = Math.round(Y(hl.y)) + 0.5;
      ctx.strokeStyle = hl.color || css("--text-primary"); ctx.lineWidth = hl.width || 1;
      ctx.beginPath(); ctx.moveTo(p.l, y); ctx.lineTo(w - p.r, y); ctx.stroke();
      if (hl.label) {
        ctx.fillStyle = css("--text-primary"); ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        ctx.font = `600 11px ${css("--font")}`;
        const tw = ctx.measureText(hl.label).width;
        ctx.fillStyle = surface; ctx.globalAlpha = 0.85; ctx.fillRect(p.l + 4, y - 16, tw + 8, 14); ctx.globalAlpha = 1;
        ctx.fillStyle = css("--text-primary"); ctx.fillText(hl.label, p.l + 8, y - 3);
        ctx.font = `11px ${css("--font")}`;
      }
    }

    // series
    ctx.save();
    ctx.beginPath(); ctx.rect(p.l, p.t - 6, w - p.l - p.r, h - p.t - p.b + 12); ctx.clip();
    for (const s of o.series) {
      if (!s.points.length) continue;
      if (s.area) {
        ctx.globalAlpha = 0.1; ctx.fillStyle = s.color;
        ctx.beginPath(); ctx.moveTo(X(s.points[0][0]), Y(S.y0));
        for (const [x, y] of s.points) ctx.lineTo(X(x), Y(y));
        ctx.lineTo(X(s.points[s.points.length - 1][0]), Y(S.y0)); ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      let pen = false;
      for (const [x, y] of s.points) {
        if (y == null || Number.isNaN(y)) { pen = false; continue; }
        if (!pen) { ctx.moveTo(X(x), Y(y)); pen = true; } else ctx.lineTo(X(x), Y(y));
      }
      ctx.stroke(); ctx.setLineDash([]);
      if (s.marker) for (const [x, y] of s.points) if (y != null) dot(ctx, X(x), Y(y), s.color, surface, 4);
    }
    for (const m of o.markers || []) {
      if (m.shape === "diamond") diamond(ctx, X(m.x), Y(m.y), m.color, surface, 7);
      else dot(ctx, X(m.x), Y(m.y), m.color, surface, m.r || 5);
    }
    ctx.restore();

    // end labels (direct labels for <=4 series that end apart)
    if (o.endLabels) {
      ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillStyle = css("--text-primary");
      const ends = o.series.filter((s) => s.points.length).map((s) => {
        const last = s.points[s.points.length - 1]; return { s, y: Y(last[1]), x: X(last[0]) };
      }).sort((a, b) => a.y - b.y);
      for (let i = 0; i < ends.length; i++) {
        if (i > 0 && ends[i].y - ends[i - 1].y < 13) continue;
        ctx.fillText(ends[i].s.short || ends[i].s.name, ends[i].x + 8, ends[i].y);
      }
    }

    // crosshair
    if (this.hoverX != null) {
      const x = Math.round(X(this.hoverX)) + 0.5;
      ctx.strokeStyle = css("--axis"); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, p.t); ctx.lineTo(x, h - p.b); ctx.stroke();
      for (const s of o.series) {
        const pt = nearest(s.points, this.hoverX);
        if (pt && pt[1] != null) dot(ctx, X(pt[0]), Y(pt[1]), s.color, surface, 4.5);
      }
    }
    this._S = S;
  }

  _hover(e) {
    const o = this.opts;
    if (!this._S || !o.series || !o.series.some((s) => s.points.length)) return;
    const rect = this.canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    let xv = this._S.Xinv(px);
    const ref = o.series.reduce((a, s) => (s.points.length > a.length ? s.points : a), []);
    const pt = nearest(ref, xv);
    if (!pt) return;
    xv = pt[0];
    if (o.xType === "cat") xv = Math.round(xv);
    this.hoverX = xv;
    this.draw();
    const rows = o.series.map((s) => ({ s, pt: nearest(s.points, xv) })).filter((r) => r.pt);
    const html = o.tooltip ? o.tooltip(xv, rows) : defaultTip(o, xv, rows);
    if (html) tooltip.show(html, e.clientX, e.clientY); else tooltip.hide();
  }
}

function defaultTip(o, xv, rows) {
  const xs = o.xType === "cat" ? o.xCats[xv] : (o.xFmt || ((v) => fmt(v)))(xv);
  return `<div class="tt-title">${xs}</div>` + rows.map((r) =>
    `<div class="tt-row"><span class="key" style="background:${r.s.color}"></span>${r.s.name}<b>${(o.yFmt || fmt)(r.pt[1])}</b></div>`).join("");
}

function nearest(points, x) {
  if (!points.length) return null;
  let best = points[0], bd = Infinity;
  for (const pt of points) { const d = Math.abs(pt[0] - x); if (d < bd) { bd = d; best = pt; } }
  return best;
}

export function dot(ctx, x, y, color, ring, r = 4) {
  ctx.beginPath(); ctx.arc(x, y, r + 2, 0, Math.PI * 2); ctx.fillStyle = ring; ctx.fill();
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
}

function diamond(ctx, x, y, color, ring, r) {
  const path = (rr) => { ctx.beginPath(); ctx.moveTo(x, y - rr); ctx.lineTo(x + rr, y); ctx.lineTo(x, y + rr); ctx.lineTo(x - rr, y); ctx.closePath(); };
  path(r + 2.5); ctx.fillStyle = ring; ctx.fill();
  path(r); ctx.fillStyle = color; ctx.fill();
}

// --------------------------------------------------------------------------------------
// Horizontal grouped bars. data: [{label, values:[v per series]}], series:[{name,color}]
// --------------------------------------------------------------------------------------
export class HBarChart {
  constructor(canvas, opts) {
    this.canvas = canvas; this.opts = opts; this.hover = null;
    canvas.addEventListener("mousemove", (e) => this._hover(e));
    canvas.addEventListener("mouseleave", () => { this.hover = null; tooltip.hide(); this.draw(); });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  set(o) { Object.assign(this.opts, o); this.draw(); }
  draw() {
    const o = this.opts; if (!o.data) return;
    const { ctx, w, h } = setupCanvas(this.canvas);
    const p = Object.assign({ l: 120, r: 44, t: 4, b: 26 }, o.padding || {});
    const ink = css("--text-primary"), ink2 = css("--text-secondary"), grid = css("--grid"), axis = css("--axis");
    const max = o.max ?? Math.max(...o.data.flatMap((d) => d.values), 1e-9);
    const X = (v) => p.l + (v / max) * (w - p.l - p.r);
    const band = (h - p.t - p.b) / o.data.length;
    const ns = o.series.length;
    const thick = Math.min(10, (band - 6) / ns - 2);
    ctx.font = `11px ${css("--font")}`;
    ctx.strokeStyle = grid; ctx.fillStyle = ink2; ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const v of niceTicks(0, max, 4)) {
      const x = Math.round(X(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, p.t); ctx.lineTo(x, h - p.b); ctx.stroke();
      ctx.fillText((o.xFmt || ((d) => d))(v), x, h - p.b + 6);
    }
    ctx.strokeStyle = axis; ctx.beginPath(); ctx.moveTo(p.l + 0.5, p.t); ctx.lineTo(p.l + 0.5, h - p.b); ctx.stroke();
    this._rects = [];
    o.data.forEach((d, i) => {
      const yc = p.t + band * i + band / 2;
      ctx.fillStyle = ink; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(d.label, p.l - 8, yc);
      const groupH = ns * thick + (ns - 1) * 2;
      d.values.forEach((v, j) => {
        const y = yc - groupH / 2 + j * (thick + 2);
        const bw = Math.max(X(v) - p.l, v > 0 ? 2 : 0);
        ctx.globalAlpha = this.hover && this.hover.i !== i ? 0.45 : 1;
        if (bw > 0) { roundRectPath(ctx, p.l + 1, y, bw, thick, 4, "right"); ctx.fillStyle = o.series[j].color; ctx.fill(); }
        ctx.globalAlpha = 1;
        this._rects.push({ i, j, x0: p.l, x1: p.l + Math.max(bw, 40), y0: y - 1, y1: y + thick + 1 });
      });
      if (o.valueLabel) {
        const v = d.values[0];
        ctx.fillStyle = ink2; ctx.textAlign = "left";
        const y = yc - groupH / 2 + thick / 2;
        ctx.fillText(o.valueLabel(v), p.l + Math.max(X(v) - p.l, 0) + 6, y);
      }
      this._band = { p, band };
    });
  }
  _hover(e) {
    const r = this.canvas.getBoundingClientRect();
    const y = e.clientY - r.top;
    if (!this._band) return;
    const i = Math.floor((y - this._band.p.t) / this._band.band);
    const d = this.opts.data[i];
    if (!d) { this.hover = null; tooltip.hide(); this.draw(); return; }
    this.hover = { i }; this.draw();
    tooltip.show(this.opts.tooltip ? this.opts.tooltip(d) : `<div class="tt-title">${d.label}</div>` +
      this.opts.series.map((s, j) => `<div class="tt-row"><span class="key" style="background:${s.color}"></span>${s.name}<b>${fmt(d.values[j])}</b></div>`).join(""),
      e.clientX, e.clientY);
  }
}

// --------------------------------------------------------------------------------------
// Columns over a (log) frequency axis. data: [{x0,x1,value}]
// --------------------------------------------------------------------------------------
export class BandChart {
  constructor(canvas, opts) {
    this.canvas = canvas; this.opts = opts; this.hover = -1;
    canvas.addEventListener("mousemove", (e) => this._hover(e));
    canvas.addEventListener("mouseleave", () => { this.hover = -1; tooltip.hide(); this.draw(); });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  set(o) { Object.assign(this.opts, o); this.draw(); }
  draw() {
    const o = this.opts; if (!o.data) return;
    const { ctx, w, h } = setupCanvas(this.canvas);
    const p = { l: 44, r: 12, t: 8, b: 30 };
    const lo = Math.log10(o.data[0].x0), hi = Math.log10(o.data[o.data.length - 1].x1);
    const X = (v) => p.l + ((Math.log10(v) - lo) / (hi - lo)) * (w - p.l - p.r);
    const max = Math.max(...o.data.map((d) => d.value)) * 1.08;
    const Y = (v) => p.t + (1 - v / max) * (h - p.t - p.b);
    ctx.font = `11px ${css("--font")}`;
    ctx.strokeStyle = css("--grid"); ctx.fillStyle = css("--text-secondary"); ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const v of niceTicks(0, max, 4)) {
      const y = Math.round(Y(v)) + 0.5; ctx.beginPath(); ctx.moveTo(p.l, y); ctx.lineTo(w - p.r, y); ctx.stroke();
      ctx.fillText(o.yFmt ? o.yFmt(v) : v, p.l - 6, y);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const f of [100, 250, 500, 1000, 2000, 4000, 8000]) {
      if (f < o.data[0].x0 || f > o.data[o.data.length - 1].x1) continue;
      ctx.fillText(f >= 1000 ? `${f / 1000}k` : f, X(f), h - p.b + 6);
    }
    ctx.fillText("frequency band (Hz, log scale)", p.l + (w - p.l - p.r) / 2, h - 14);
    this._cols = [];
    o.data.forEach((d, i) => {
      const x0 = X(d.x0) + 1, x1 = X(d.x1) - 1;               // 2px surface gap between columns
      const bw = Math.min(x1 - x0, 24), xc = (x0 + x1) / 2;
      ctx.globalAlpha = this.hover >= 0 && this.hover !== i ? 0.45 : 1;
      roundRectPath(ctx, xc - bw / 2, Y(d.value), bw, Y(0) - Y(d.value), 4, "top");
      ctx.fillStyle = o.color || css("--series-1"); ctx.fill(); ctx.globalAlpha = 1;
      this._cols.push([X(d.x0), X(d.x1)]);
    });
    ctx.strokeStyle = css("--axis"); ctx.beginPath(); ctx.moveTo(p.l, Math.round(Y(0)) + 0.5); ctx.lineTo(w - p.r, Math.round(Y(0)) + 0.5); ctx.stroke();
  }
  _hover(e) {
    const r = this.canvas.getBoundingClientRect(); const x = e.clientX - r.left;
    const i = (this._cols || []).findIndex(([a, b]) => x >= a && x < b);
    this.hover = i; this.draw();
    if (i < 0) { tooltip.hide(); return; }
    const d = this.opts.data[i];
    tooltip.show(`<div class="tt-title">${Math.round(d.x0)}–${Math.round(d.x1)} Hz</div><div class="tt-row">share of model gain<b>${(d.value * 100).toFixed(1)}%</b></div>`, e.clientX, e.clientY);
  }
}

// --------------------------------------------------------------------------------------
// Scrolling spectrogram waterfall. push(cols) where cols = Uint8 array [sub][mels]
// --------------------------------------------------------------------------------------
export class Waterfall {
  constructor(canvas, { mels = 48, sub = 4, windows = 240 } = {}) {
    this.canvas = canvas; this.mels = mels; this.sub = sub; this.windows = windows;
    this.buf = document.createElement("canvas");
    this.buf.width = windows * sub; this.buf.height = mels;
    this.bctx = this.buf.getContext("2d");
    this.lut = null; this.count = 0;
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  buildLut() {
    // sequential single-hue ramp (blue), dark surface -> light at high energy
    const stops = [css("--surface-1"), "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"].map(hex);
    this.lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const f = (i / 255) * (stops.length - 1), k = Math.min(Math.floor(f), stops.length - 2), t = f - k;
      for (let c = 0; c < 3; c++) this.lut[i * 3 + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * t;
    }
  }
  clear() { this.bctx.clearRect(0, 0, this.buf.width, this.buf.height); this.count = 0; this.draw(); }
  push(spec) {
    if (!this.lut) this.buildLut();
    const W = this.buf.width, H = this.mels, s = this.sub;
    const img = this.bctx.getImageData(s, 0, W - s, H);
    this.bctx.putImageData(img, 0, 0);
    const col = this.bctx.createImageData(s, H);
    for (let k = 0; k < s; k++) for (let m = 0; m < H; m++) {
      const v = spec ? spec[k * H + m] : 0;
      const o = ((H - 1 - m) * s + k) * 4;
      col.data[o] = this.lut[v * 3]; col.data[o + 1] = this.lut[v * 3 + 1]; col.data[o + 2] = this.lut[v * 3 + 2]; col.data[o + 3] = 255;
    }
    this.bctx.putImageData(col, W - s, 0);
    this.count++;
  }
  draw(padL = 44, padR = 16) {
    const { ctx, w, h } = setupCanvas(this.canvas);
    ctx.fillStyle = css("--surface-1"); ctx.fillRect(padL, 0, w - padL - padR, h);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.buf, padL, 0, w - padL - padR, h);
    ctx.font = `11px ${css("--font")}`; ctx.fillStyle = css("--text-secondary"); ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText("8k", padL - 6, 8); ctx.fillText("Hz", padL - 6, h / 2); ctx.fillText("100", padL - 6, h - 8);
  }
}

function hex(c) {
  c = c.replace("#", "");
  if (c.length === 3) c = c.split("").map((x) => x + x).join("");
  return [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16));
}
