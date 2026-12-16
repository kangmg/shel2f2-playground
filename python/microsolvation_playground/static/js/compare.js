/* Engine comparison (IR overlay, optimisation overlay) and the aseview panels.
   Loaded after app.js and shares its globals ($, el, api, state, log, fmt, ...). */
"use strict";

const ENGINE_ORDER = ["shellff", "mena", "orbmol", "toy"];
const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_SSE = 3;            // keep browser connection slots free for API calls
const cmp = {
  ir: null, optimize: null,   // per task: {id, task, children:[{key, engine, variant, id}], live:{}, summary, results:{}}
  hidden: new Set(), sticks: true, stacked: false, showInput: false, view: "single",
};

const engColor = (engine) => `var(--eng-${engine}, var(--series-1))`;
const seriesLabel = (key) => key.endsWith(":solute") ? `${key.split(":")[0]} · bare solute` : key;
const isSolute = (key) => key.endsWith(":solute");
const engOf = (key) => key.split(":")[0];

function lineKey(engine, dashed = false) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "lkey"); svg.setAttribute("width", "18"); svg.setAttribute("height", "8");
  svg.setAttribute("aria-hidden", "true");
  const l = document.createElementNS(SVG_NS, "line");
  for (const [k, v] of Object.entries({x1: 1, x2: 17, y1: 4, y2: 4})) l.setAttribute(k, v);
  l.style.stroke = engColor(engine);
  l.style.strokeWidth = "2";
  l.style.strokeLinecap = "round";
  if (dashed) l.style.strokeDasharray = "4 3";
  svg.append(l);
  return svg;
}

/* ---------------- controls ---------------- */
function buildCompareChecks() {
  const box = $("cmp-box");
  box.textContent = "";
  const list = [...state.engines].sort((a, b) => ENGINE_ORDER.indexOf(a.name) - ENGINE_ORDER.indexOf(b.name));
  for (const e of list) {
    const cb = el("input", {type: "checkbox", value: e.name, "data-engine": e.name});
    cb.checked = !!e.available;
    cb.disabled = !e.available;
    box.append(el("label", {class: "check", title: e.available ? e.label : (e.reason || "not installed")},
      cb, lineKey(e.name), `${e.name}${e.available ? "" : " (not installed)"}`));
  }
}
function checkedEngines() {
  return [...$("cmp-box").querySelectorAll("input[type=checkbox]")].filter((c) => c.checked && !c.disabled).map((c) => c.value);
}

/* ---------------- running a comparison ---------------- */
async function runCompare(task, engines) {
  if (state.job && !state.job.finished) { log("a job is already running; cancel it first", "err"); return; }
  if (!(await checkStructure())) return;
  engines = engines || checkedEngines();
  if (!engines.length) { log("tick at least one engine to compare", "err"); return; }
  const structure = structureSpec();
  const params = task === "ir" ? {...irParams()} : {fmax: 0.02};
  const body = {task, structure, params, engines, bare_solute: task === "ir" && $("bare-solute").checked && !$("bare-solute").disabled};
  $("log").textContent = "";
  setBar(0);
  let r;
  try { r = await api("/api/compare", body); } catch (e) { log(`submit failed: ${e.message}`, "err"); return; }
  const g = {id: r.id, task, spec: body, children: r.jobs, live: {}, summary: null, results: {}, t0: performance.now()};
  for (const c of g.children) g.live[c.id] = {state: c.state, fraction: 0, stage: "", error: null, opened: false, closed: false};
  cmp[task] = g;
  if (task === "ir") cmp.hidden.clear();
  state.job = {group: r.id, task: `compare-${task}`, finished: false};
  $("cancel").disabled = false;
  setJobState("queued");
  log(`comparing ${task === "ir" ? "IR" : "optimisation"} with ${engines.join(", ")}` +
      (body.bare_solute ? " (+ bare solute)" : "") + `, ${g.children.length} jobs run one after another`);
  if (task === "ir") { setIRView("compare"); renderIRCompare(); switchTab("ir"); }
  else { renderOptCompare(); switchTab("optcmp"); }
  pumpSSE(g);
}

function pumpSSE(g) {
  const open = g.children.filter((c) => g.live[c.id].opened && !g.live[c.id].closed).length;
  let slots = MAX_SSE - open;
  for (const c of g.children) {
    if (slots <= 0) break;
    const lv = g.live[c.id];
    if (lv.opened) continue;
    lv.opened = true; slots--;
    followChild(g, c);
  }
}

function followChild(g, c) {
  const lv = g.live[c.id];
  const es = new EventSource(`/api/jobs/${c.id}/events`);
  const on = (type, fn) => es.addEventListener(type, (ev) => fn(JSON.parse(ev.data)));
  const tag = `[${seriesLabel(c.key)}]`;
  on("state", (d) => {
    lv.state = d.state;
    if (d.state === "running") lv.started = performance.now();
    if (["done", "failed", "cancelled"].includes(d.state)) {
      es.close(); lv.closed = true;
      if (d.state === "done") lv.fraction = 1;
      log(`${tag} ${d.state}`, d.state === "failed" ? "err" : undefined);
      refreshGroup(g);
      pumpSSE(g);
    }
    updateStatus(g);
  });
  on("log", (d) => { if (d.stream !== "stderr") log(`${tag} ${d.message}`); });
  on("progress", (d) => {
    if (d.fraction !== undefined) lv.fraction = d.fraction;
    const parts = [d.stage];
    if (d.step !== undefined) parts.push(`step ${d.step}`);
    if (d.fmax !== undefined) parts.push(`fmax ${fmt(d.fmax, 3)}`);
    if (d.done !== undefined) parts.push(`${d.done}/${d.total}`);
    lv.stage = parts.join(" · ");
    updateStatus(g);
  });
  on("error", (d) => { lv.error = d.message; log(`${tag} error: ${d.message}`, "err"); updateStatus(g); });
  on("result", (d) => { g.results[c.key] = d; });
  es.onerror = () => { if (lv.closed) es.close(); };
}

async function refreshGroup(g) {
  try { g.summary = await api(`/api/compare/${g.id}`); } catch (e) { log(`comparison: ${e.message}`, "err"); return; }
  const done = g.children.every((c) => ["done", "failed", "cancelled"].includes(g.live[c.id].state));
  if (done && state.job && state.job.group === g.id && !state.job.finished) {
    state.job.finished = true;
    $("cancel").disabled = true;
    const nOk = g.children.filter((c) => g.live[c.id].state === "done").length;
    setJobState(nOk ? "done" : "failed");
    $("job-state").textContent = `comparison finished · ${nOk}/${g.children.length} succeeded`;
    setBar(1);
  }
  if (cmp[g.task] !== g) return;
  if (g.task === "ir") renderIRCompare(); else renderOptCompare();
  renderDownloads();
}

/* ---------------- per-engine status ---------------- */
function statusBlock(g) {
  const box = el("div", {class: "cmp-status", id: `status-${g.id}`});
  for (const c of g.children) {
    box.append(el("div", {class: "cmp-row", "data-job": c.id},
      el("span", {class: "who"}, lineKey(c.engine, isSolute(c.key)), seriesLabel(c.key)),
      el("span", {class: "st"}), el("div", {class: "progress mini"}, el("div", {class: "fill"})),
      el("span", {class: "stage"}), el("span", {class: "time"})));
  }
  return box;
}
function updateStatus(g) {
  const box = document.getElementById(`status-${g.id}`);
  let total = 0;
  for (const c of g.children) {
    const lv = g.live[c.id];
    total += ["done", "failed", "cancelled"].includes(lv.state) ? 1 : lv.fraction;
    if (!box) continue;
    const row = box.querySelector(`[data-job="${c.id}"]`);
    if (!row) continue;
    const st = row.querySelector(".st");
    st.textContent = lv.state;
    st.className = `st ${lv.state}`;
    row.querySelector(".fill").style.width = `${Math.round(Math.max(0, Math.min(1, lv.fraction)) * 100)}%`;
    row.querySelector(".stage").textContent = lv.error ? `error: ${lv.error}` : (lv.state === "running" ? lv.stage : "");
    row.querySelector(".stage").classList.toggle("err", !!lv.error);
    const s = g.summary && g.summary.children.find((x) => x.job_id === c.id);
    row.querySelector(".time").textContent = s && s.elapsed_s !== null && s.elapsed_s !== undefined ? `${fmt(s.elapsed_s, s.elapsed_s < 10 ? 2 : 1)} s` :
      (lv.state === "running" && lv.started ? `${fmt((performance.now() - lv.started) / 1000, 0)} s` : "");
  }
  if (state.job && state.job.group === g.id && !state.job.finished) {
    setBar(total / g.children.length);
    const nDone = g.children.filter((c) => ["done", "failed", "cancelled"].includes(g.live[c.id].state)).length;
    $("job-state").textContent = `running · comparison ${nDone}/${g.children.length}`;
  }
}

/* ---------------- IR view switch ---------------- */
function setIRView(view) {
  cmp.view = view;
  $("ir-single").hidden = view !== "single";
  $("ir-compare").hidden = view !== "compare";
  const sw = $("ir-switch");
  sw.hidden = !(state.irSingle && cmp.ir);
  sw.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
}

/* ---------------- IR comparison ---------------- */
function renderIRCompare() {
  const g = cmp.ir, root = $("ir-compare");
  if (!g) { root.textContent = ""; return; }
  if (root.dataset.group !== g.id) {           // new comparison: fresh containers
    root.textContent = "";
    root.dataset.group = g.id;
    root.append(el("div", {id: "irc-main"}), el("div", {id: "irc-modes"}));
  }
  const box = $("irc-main");
  box.textContent = "";
  const s = g.summary;
  const p = g.spec.params;
  box.append(el("p", {class: "note"}, `Engine comparison · ${p.hessian === "partial" ? `solute + first shell (cutoff ${p.shell_cutoff} Å)` : "full Hessian"}` +
    ` · ${p.optimize ? "each engine optimises the input first, so each spectrum is at that engine's own minimum" : "no pre-optimisation"} · FWHM ${p.fwhm} cm⁻¹`));
  box.append(statusBlock(g));
  updateStatus(g);
  const keys = s && s.combined ? Object.keys(s.combined.series) : [];
  if (!keys.length) {
    box.append(el("p", {class: "note"}, "The overlay appears as soon as the first engine finishes."));
    return;
  }
  const ctrl = el("div", {class: "row cmp-controls"});
  const sticks = el("input", {type: "checkbox"}); sticks.checked = cmp.sticks;
  sticks.addEventListener("change", () => { cmp.sticks = sticks.checked; renderIRCompare(); });
  const stacked = el("input", {type: "checkbox"}); stacked.checked = cmp.stacked;
  stacked.addEventListener("change", () => { cmp.stacked = stacked.checked; renderIRCompare(); });
  ctrl.append(el("label", {class: "check"}, sticks, "sticks"), el("label", {class: "check"}, stacked, "stacked (offset per engine)"));
  box.append(ctrl);
  if (keys.length >= 2) {
    const leg = el("div", {class: "legend", role: "group", "aria-label": "Series (click to show or hide)"});
    for (const k of keys) {
      const b = el("button", {type: "button", class: "leg", "aria-pressed": String(!cmp.hidden.has(k)),
                              title: "click to show or hide"}, lineKey(engOf(k), isSolute(k)), seriesLabel(k));
      b.addEventListener("click", () => { if (cmp.hidden.has(k)) cmp.hidden.delete(k); else cmp.hidden.add(k); renderIRCompare(); });
      leg.append(b);
    }
    box.append(leg);
  }
  const items = s.children.filter((c) => c.state === "done" && c.n_modes)
    .map((c) => ({label: seriesLabel(c.key), jobId: c.job_id, n: c.n_modes, key: c.key}));
  const sig = items.map((i) => i.jobId).join(",");
  if (!g.mv || g.mv.sig !== sig) {             // the iframe lives outside #irc-main so re-renders keep it loaded
    g.mv = {sig, mv: modesViewer(items)};
    $("irc-modes").textContent = "";
    if (g.mv.mv) $("irc-modes").append(g.mv.mv.node);
  }
  const mv = g.mv.mv;
  box.append(irCompareChart(s, keys.filter((k) => !cmp.hidden.has(k)), mv));
  box.append(el("p", {class: "note"}, "Each spectrum is normalised to its own strongest band (= 1). Absolute intensities (km/mol) " +
    "differ between engines — OrbMol's latent charges are small, so its raw |dμ/dQ|² is much lower — so the normalised spectra are what is compared."));
  box.append(compareTables(s, mv));
  const dl = el("div", {class: "dl"});
  dl.append(el("button", {type: "button", class: "ghost", onclick: () => downloadUrl(`/api/compare/${g.id}/spectrum.csv`, "ir_compare_spectra.csv")},
    "Combined spectra (CSV)"));
  for (const c of s.children.filter((x) => x.state === "done")) {
    dl.append(el("button", {type: "button", class: "ghost", onclick: () => downloadUrl(`/api/compare/${g.id}/modes.csv?key=${encodeURIComponent(c.key)}`,
      `ir_${c.key.replace(":", "_")}_modes.csv`)}, `Modes: ${seriesLabel(c.key)} (CSV)`));
  }
  box.append(dl);
}

function downloadUrl(url, name) {
  const a = el("a", {href: url, download: name});
  document.body.append(a); a.click(); a.remove();
}

function localPeaks(y, minH = 0.2) {
  const out = [];
  for (let i = 1; i < y.length - 1; i++) if (y[i] >= minH && y[i] >= y[i - 1] && y[i] > y[i + 1]) out.push(i);
  return out.sort((a, b) => y[b] - y[a]);
}

function irCompareChart(s, visible, mv) {
  const W = 760, H = cmp.stacked ? 360 : 300, m = {l: 44, r: 16, t: 24, b: 38};
  const xs = s.combined.x, series = s.combined.series;
  const xmax = xs[xs.length - 1], xmin = 0, dx = xs[1] - xs[0];
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const engines = [...new Set(visible.map(engOf))];
  const lanes = cmp.stacked ? Math.max(1, engines.length) : 1;
  const gap = 0.2, ymax = cmp.stacked ? lanes * (1 + gap) - gap : 1;
  const base = (k) => cmp.stacked ? (lanes - 1 - engines.indexOf(engOf(k))) * (1 + gap) : 0;
  const X = (v) => m.l + (xmax - v) / (xmax - xmin) * pw;              // high wavenumber on the left
  const Y = (v) => H - m.b - v / ymax * ph;
  const byKey = Object.fromEntries(s.children.map((c) => [c.key, c]));
  const wrap = el("div", {class: "chart-wrap"});
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "plot");
  svg.setAttribute("role", "img");
  svg.setAttribute("tabindex", "0");
  svg.setAttribute("aria-label", `IR spectra of ${visible.map(seriesLabel).join(", ")}: normalised intensity against wavenumber. Use the arrow keys to read values.`);
  const mk = (tag, attrs, parent = svg) => {
    const e = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    parent.append(e); return e;
  };
  const grid = mk("g", {class: "grid"});
  const ax = mk("g", {class: "axis"});
  if (cmp.stacked) {
    for (let L = 0; L < lanes; L++) {
      const b = L * (1 + gap);
      mk("line", {x1: m.l, x2: W - m.r, y1: Y(b + 1), y2: Y(b + 1)}, grid);
      mk("line", {x1: m.l, x2: W - m.r, y1: Y(b), y2: Y(b)}, L ? grid : ax);
      mk("text", {x: m.l - 6, y: Y(b) + 4, "text-anchor": "end"}).textContent = "0";
      mk("text", {x: m.l - 6, y: Y(b + 1) + 4, "text-anchor": "end"}).textContent = "1";
    }
  } else {
    for (const v of [0.25, 0.5, 0.75, 1]) mk("line", {x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v)}, grid);
    mk("line", {x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0)}, ax);
    for (const v of [0, 0.5, 1]) mk("text", {x: m.l - 6, y: Y(v) + 4, "text-anchor": "end"}).textContent = v.toFixed(1);
  }
  const step = xmax > 3000 ? 500 : 250;
  for (let v = 0; v <= xmax; v += step) {
    mk("line", {x1: X(v), x2: X(v), y1: Y(0), y2: Y(0) + 4}, ax);
    mk("text", {x: X(v), y: Y(0) + 16, "text-anchor": "middle"}).textContent = v;
  }
  mk("text", {x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle"}).textContent = "Wavenumber (cm⁻¹)";
  mk("text", {x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})`}).textContent =
    cmp.stacked ? "Normalised intensity (offset)" : "Normalised intensity";
  // sticks under the curves
  if (cmp.sticks) {
    const gs = mk("g", {class: "sticks"});
    for (const k of visible) {
      const c = byKey[k];
      if (!c || !c.intensity) continue;
      c.frequencies.forEach((f, i) => {
        if (f <= 0 || c.intensity[i] <= 0.004) return;
        const ln = mk("line", {class: "stick", x1: X(f), x2: X(f), y1: Y(base(k)), y2: Y(base(k) + c.intensity[i])}, gs);
        ln.style.stroke = engColor(c.engine);
        if (isSolute(k)) ln.style.strokeDasharray = "2 2";
      });
    }
  }
  // curves
  const screen = {};
  for (const k of visible) {
    const y = series[k], b = base(k);
    let d = "";
    const pts = new Array(y.length);
    for (let i = 0; i < y.length; i++) {
      const px = X(xs[i]), py = Y(b + y[i]);
      pts[i] = py;
      d += `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`;
    }
    screen[k] = pts;
    const path = mk("path", {class: "curve", d});
    path.style.stroke = engColor(engOf(k));
    if (isSolute(k)) path.style.strokeDasharray = "6 4";
  }
  // direct labels at peaks, only where they collide with nothing
  if (visible.length >= 2) {
    const placed = [];
    const charW = 6.4, hgt = 13;
    for (const k of visible) {
      const text = seriesLabel(k);
      const w = text.length * charW + 4;
      for (const i of localPeaks(series[k]).slice(0, 6)) {
        const cx = X(xs[i]), top = Y(base(k) + series[k][i]) - 6;
        const box = {x0: cx - w / 2, x1: cx + w / 2, y0: top - hgt, y1: top};
        if (box.x0 < m.l || box.x1 > W - m.r || box.y0 < 2) continue;
        if (placed.some((p) => !(box.x1 < p.x0 - 4 || box.x0 > p.x1 + 4 || box.y1 < p.y0 - 2 || box.y0 > p.y1 + 2))) continue;
        let hit = false;
        for (const kk of visible) {
          const pts = screen[kk];
          const j0 = Math.max(0, Math.floor((xmax - (box.x1 - m.l) / pw * xmax) / dx));
          const j1 = Math.min(pts.length - 1, Math.ceil((xmax - (box.x0 - m.l) / pw * xmax) / dx));
          // other series: also keep clear just below the label, so a label never sits over two coincident peaks
          const below = kk === k ? 2 : 28;
          for (let j = j0; j <= j1 && !hit; j++) if (pts[j] >= box.y0 - 3 && pts[j] <= box.y1 + below) hit = true;
          if (hit) break;
        }
        if (hit) continue;
        placed.push(box);
        mk("text", {class: "dlabel", x: cx, y: top - 2, "text-anchor": "middle"}).textContent = text;
        break;
      }
    }
  }
  // hover layer
  const cross = mk("line", {class: "cross", y1: m.t, y2: Y(0), x1: -10, x2: -10});
  const dots = Object.fromEntries(visible.map((k) => {
    const c = mk("circle", {class: "hdot", r: 4, cx: -10, cy: -10});
    c.style.fill = engColor(engOf(k));
    return [k, c];
  }));
  const hit = mk("rect", {x: m.l, y: m.t, width: pw, height: ph, fill: "transparent"});
  const tip = $("tooltip");
  let cur = null;
  const nearestMode = (c, wn) => {
    let best = -1, bd = Infinity;
    c.frequencies.forEach((f, i) => { if (f > 0 && Math.abs(f - wn) < bd) { bd = Math.abs(f - wn); best = i; } });
    return best;
  };
  const show = (j, clientX, clientY) => {
    j = Math.max(0, Math.min(xs.length - 1, j));
    cur = j;
    const wn = xs[j];
    cross.setAttribute("x1", X(wn)); cross.setAttribute("x2", X(wn));
    tip.textContent = "";
    tip.append(el("strong", {}, `${fmt(wn, 0)} cm⁻¹`));
    for (const k of visible) {
      const v = series[k][j];
      dots[k].setAttribute("cx", X(wn)); dots[k].setAttribute("cy", Y(base(k) + v));
      const c = byKey[k];
      const nm = c ? nearestMode(c, wn) : -1;
      tip.append(el("div", {class: "trow"}, lineKey(engOf(k), isSolute(k)), el("strong", {}, fmt(v, 3)), " ",
        el("span", {class: "muted"}, seriesLabel(k)),
        nm >= 0 ? el("span", {class: "muted"}, ` · nearest mode ${nm + 1}: ${fmt(c.frequencies[nm], 1)} cm⁻¹ (I ${fmt(c.intensity ? c.intensity[nm] : null, 2)})`) : null));
    }
    tip.hidden = false;
    const r = svg.getBoundingClientRect();
    const px = clientX !== undefined ? clientX : r.left + X(wn) / W * r.width;
    const py = clientY !== undefined ? clientY : r.top + m.t / H * r.height;
    tip.style.left = `${Math.min(px + 14, window.innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${py + 10}px`;
  };
  const hide = () => {
    tip.hidden = true; cross.setAttribute("x1", -10); cross.setAttribute("x2", -10);
    for (const d of Object.values(dots)) { d.setAttribute("cx", -10); d.setAttribute("cy", -10); }
  };
  const toIndex = (ev) => {
    const pt = svg.createSVGPoint();
    pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const wn = xmax - (p.x - m.l) / pw * (xmax - xmin);
    return Math.round((wn - xs[0]) / dx);
  };
  hit.addEventListener("pointermove", (ev) => show(toIndex(ev), ev.clientX, ev.clientY));
  hit.addEventListener("pointerleave", hide);
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
    ev.preventDefault();
    const stepCm = ev.shiftKey ? 50 : 5;
    const j0 = cur === null ? Math.round(1700 / dx) : cur;
    show(j0 + (ev.key === "ArrowLeft" ? 1 : -1) * Math.round(stepCm / dx));   // left = higher wavenumber
  });
  hit.addEventListener("click", (ev) => {
    if (!mv || !mv.current()) return;
    const c = s.children.find((x) => x.job_id === mv.current());
    if (!c || !visible.includes(c.key)) return;
    const nm = nearestMode(c, xs[toIndex(ev)]);
    if (nm >= 0) mv.select(c.job_id, nm);
  });
  wrap.append(svg);
  return wrap;
}

function compareTables(s, mv) {
  const grid = el("div", {class: "cmp-tables"});
  for (const c of s.children) {
    const card = el("div", {class: "mtable"});
    card.append(el("div", {class: "mtable-head"}, lineKey(c.engine, isSolute(c.key)), el("strong", {}, seriesLabel(c.key))));
    if (c.state !== "done") {
      card.append(el("p", {class: `note ${c.state === "failed" ? "err" : ""}`},
        c.state === "failed" ? `failed: ${c.error || "unknown error"}` : c.state));
      grid.append(card);
      continue;
    }
    const meta = [`${c.n_modes} modes`, c.n_imaginary ? `${c.n_imaginary} imaginary` : null,
      `${c.hessian === "partial" ? "partial" : "full"} Hessian, ${c.n_force_calls} force calls`, `${fmt(c.elapsed_s, c.elapsed_s < 10 ? 2 : 1)} s`,
      c.max_km_mol !== null ? `strongest ${fmt(c.max_km_mol, 1)} km/mol` : null,
      c.rmsd_to_input ? `moved ${fmt(c.rmsd_to_input.all, 3)} Å RMSD from input` : null].filter(Boolean);
    card.append(el("p", {class: "note"}, meta.join(" · ")));
    if (!c.top_modes.length) { card.append(el("p", {class: "note"}, "no intensities")); grid.append(card); continue; }
    const tbody = el("tbody");
    for (const t of c.top_modes) {
      const tr = el("tr", {tabindex: "0", title: "click to animate this mode"},
        el("td", {}, t.mode), el("td", {}, fmt(t.frequency, 1)), el("td", {}, fmt(t.intensity, 3)));
      const go = () => {
        grid.querySelectorAll("tr.sel").forEach((r) => r.classList.remove("sel"));
        tr.classList.add("sel");
        if (mv) mv.select(c.job_id, t.mode - 1);
        else {
          const r = cmp.ir && cmp.ir.results[c.key];
          if (r) {
            showStructure({symbols: r.symbols, pos: r.pos, charges: null, title: `${seriesLabel(c.key)} IR geometry`});
            animateMode(r.displacements[t.mode - 1], `${seriesLabel(c.key)} · mode ${t.mode} · ${fmt(t.frequency, 1)} cm⁻¹`);
          }
        }
      };
      tr.addEventListener("click", go);
      tr.addEventListener("keydown", (ev) => { if (ev.key === "Enter") go(); });
      tbody.append(tr);
    }
    card.append(el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "mode"), el("th", {}, "ν (cm⁻¹)"), el("th", {}, "I (norm.)"))), tbody));
    grid.append(card);
  }
  return grid;
}

/* ---------------- aseview normal-mode panel ---------------- */
/* items: [{label, jobId, n}] -> {node, select(jobId, modeIndex), current()} or null without aseview */
function modesViewer(items) {
  if (!state.viewers || !state.viewers.aseview || !items.length) return null;
  const node = el("div", {class: "aseview-panel"});
  const head = el("div", {class: "row tight"});
  let jobId = items[0].jobId, loaded = false, pending = null;
  const sel = el("select", {"aria-label": "Engine whose modes are animated"});
  for (const it of items) sel.append(el("option", {value: it.jobId}, it.label));
  const caption = el("span", {class: "note"});
  if (items.length > 1) head.append(el("label", {}, "Animate modes of", sel));
  head.append(caption);
  const frame = el("iframe", {class: "aseview", title: "normal-mode viewer (aseview)", loading: "lazy"});
  const load = (id, mode) => {
    jobId = id; loaded = false; pending = null;
    sel.value = id;
    frame.src = `/api/jobs/${id}/modes.html?mode=${mode}`;
    caption.textContent = `mode ${mode + 1}`;
  };
  frame.addEventListener("load", () => {
    loaded = true;
    if (pending !== null) { frame.contentWindow.postMessage({type: "setSettings", settings: {modeIndex: pending}}, "*"); pending = null; }
  });
  sel.addEventListener("change", () => load(sel.value, 0));
  node.append(head, frame, el("p", {class: "note"}, "aseview NormalViewer · drag to rotate · amplitude 0.6 Å for the largest atomic displacement"));
  load(jobId, 0);
  return {
    node,
    current: () => jobId,
    select(id, mode) {
      const it = items.find((x) => x.jobId === id);
      caption.textContent = `${it ? it.label : ""} mode ${mode + 1}`;
      if (id !== jobId) { load(id, mode); caption.textContent = `${it ? it.label : ""} mode ${mode + 1}`; return; }
      if (loaded) frame.contentWindow.postMessage({type: "setSettings", settings: {modeIndex: mode}}, "*");
      else pending = mode;
    },
  };
}

/* ---------------- optimisation comparison ---------------- */
function renderOptCompare() {
  const g = cmp.optimize, box = $("tab-optcmp");
  box.textContent = "";
  if (!g) return;
  const s = g.summary;
  box.append(el("p", {class: "note"}, `Each engine optimises the same input structure (fmax ${g.spec.params.fmax} eV/Å). ` +
    "The overlay is Kabsch-aligned on the first structure shown."));
  box.append(statusBlock(g));
  updateStatus(g);
  const done = s ? s.children.filter((c) => c.state === "done") : [];
  const legend = el("div", {class: "legend static"});
  if (cmp.showInput) legend.append(el("span", {class: "leg"}, el("span", {class: "swatch input"}), "input"));
  for (const c of (s ? s.children : g.children.map((x) => ({key: x.key, engine: x.engine, state: "queued"})))) {
    legend.append(el("span", {class: "leg"}, el("span", {class: "swatch", style: `background:${engColor(c.engine)}`}),
      c.key + (c.state === "failed" ? " (failed)" : "")));
  }
  const inp = el("input", {type: "checkbox"}); inp.checked = cmp.showInput;
  inp.addEventListener("change", () => { cmp.showInput = inp.checked; renderOptCompare(); });
  const layout = el("div", {class: "opt-layout"});
  const left = el("div", {class: "opt-view"});
  left.append(el("div", {class: "row tight"}, legend, el("label", {class: "check"}, inp, "show input (grey)")));
  if (!done.length) left.append(el("p", {class: "note"}, "The overlay appears as soon as the first engine finishes."));
  else if (state.viewers && state.viewers.aseview) {
    left.append(el("iframe", {class: "aseview tall", title: "optimised structures overlay (aseview)",
      src: `/api/compare/${g.id}/overlay.html?input=${cmp.showInput ? 1 : 0}&n=${done.length}`}));
  } else {
    left.append(el("p", {class: "note"}, "aseview is not installed: click a row to show that engine's structure in the 3D viewer above."));
  }
  layout.append(left);
  if (s) layout.append(optTables(g, s));
  box.append(layout);
}

function optTables(g, s) {
  const side = el("div", {class: "opt-side"});
  const tbody = el("tbody");
  for (const c of s.children) {
    if (c.state !== "done") {
      tbody.append(el("tr", {}, el("td", {}, el("span", {class: "who"}, lineKey(c.engine), c.key)),
        el("td", {colspan: "6", class: c.state === "failed" ? "err" : ""}, c.state === "failed" ? `failed: ${c.error || "error"}` : c.state)));
      continue;
    }
    const tr = el("tr", {tabindex: "0", title: "show in the 3D viewer"},
      el("td", {}, el("span", {class: "who"}, lineKey(c.engine), c.key)), el("td", {}, fmt(c.energy, 5)), el("td", {}, c.steps),
      el("td", {}, c.converged ? "yes" : "no"), el("td", {}, fmt(c.fmax, 4)),
      el("td", {}, c.rmsd_to_input ? `${fmt(c.rmsd_to_input.heavy, 3)} / ${fmt(c.rmsd_to_input.all, 3)}` : "–"),
      el("td", {}, fmt(c.elapsed_s, c.elapsed_s < 10 ? 2 : 1)));
    tr.addEventListener("click", () => {
      const r = g.results[c.key];
      if (r) showStructure({symbols: parseXYZ(r.xyz).symbols, pos: r.pos, charges: r.charges || null, title: `${c.key} optimised · ${fmt(r.energy, 5)} eV`});
    });
    tbody.append(tr);
  }
  side.append(el("div", {class: "table-wrap"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "engine"), el("th", {}, "E (eV)"),
    el("th", {}, "steps"), el("th", {}, "conv."), el("th", {}, "fmax"), el("th", {}, "RMSD to input heavy / all (Å)"), el("th", {}, "time (s)"))), tbody)));
  const R = s.rmsd;
  if (R && R.keys.length >= 2) {
    const head = el("tr", {}, el("th", {}, "RMSD (Å) heavy / all"), ...R.keys.map((k) => el("th", {}, k)));
    const body = el("tbody");
    R.keys.forEach((a, i) => body.append(el("tr", {}, el("td", {}, a), ...R.keys.map((b, j) =>
      el("td", {}, i === j ? "–" : `${fmt(R.heavy[i][j], 3)} / ${fmt(R.all[i][j], 3)}`)))));
    side.append(el("p", {class: "note"}, "Pairwise RMSD after Kabsch alignment (heavy atoms; all atoms). Energies are not comparable across engines."),
      el("table", {}, el("thead", {}, head), body));
  }
  const dl = el("div", {class: "dl"});
  dl.append(el("button", {type: "button", class: "ghost", onclick: () => {
    const txt = s.children.filter((c) => c.state === "done" && g.results[c.key]).map((c) => g.results[c.key].xyz).join("");
    download("optimised_by_engine.xyz", txt);
  }}, "Optimised structures (multi-frame XYZ)"));
  side.append(dl);
  return side;
}

/* ---------------- downloads tab ---------------- */
function compareDownloads(add) {
  const g = cmp.ir;
  if (g && g.summary && Object.keys(g.summary.combined.series).length) {
    add("IR comparison: combined spectra (CSV)", () => downloadUrl(`/api/compare/${g.id}/spectrum.csv`, "ir_compare_spectra.csv"));
    for (const c of g.summary.children.filter((x) => x.state === "done")) {
      add(`IR comparison: modes ${seriesLabel(c.key)} (CSV)`, () => downloadUrl(`/api/compare/${g.id}/modes.csv?key=${encodeURIComponent(c.key)}`,
        `ir_${c.key.replace(":", "_")}_modes.csv`));
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  $("ir-switch").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setIRView(b.dataset.view)));
  syncCompareMode();
});
