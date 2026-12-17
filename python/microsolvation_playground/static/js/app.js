/* microsolvation playground front end: plain JS, no network beyond the local server. */
"use strict";

const EV_TO_KCAL = 23.060548;
const EXAMPLES = {
  "water": [0, 1, "3\nwater\nO 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200\n"],
  "carbon dioxide": [0, 1, "3\nCO2\nC 0.000000 0.000000 0.000000\nO 0.000000 0.000000 1.160000\nO 0.000000 0.000000 -1.160000\n"],
  "methanol": [0, 1, "6\nmethanol\nC -0.046 0.663 0.000\nO -0.046 -0.756 0.000\nH -1.086 0.975 0.000\nH 0.433 1.080 0.892\nH 0.433 1.080 -0.892\nH 0.861 -1.085 0.000\n"],
  "acetate (-1)": [-1, 1, "7\nacetate\nC 0.000 0.000 0.000\nC 1.530 0.000 0.000\nO 2.130 1.100 0.000\nO 2.130 -1.100 0.000\nH -0.370 1.020 0.000\nH -0.370 -0.510 0.890\nH -0.370 -0.510 -0.890\n"],
  "ammonium (+1)": [1, 1, "5\nammonium\nN 0.000 0.000 0.000\nH 0.589 0.589 0.589\nH -0.589 -0.589 0.589\nH -0.589 0.589 -0.589\nH 0.589 -0.589 -0.589\n"],
};

const $ = (id) => document.getElementById(id);
const state = {
  engines: [], solvents: [], job: null, es: null, viewer: null,
  current: null,      // {symbols, pos, charges, fragment_ids, formal_charges, charge, spin, title}
  last: {},           // last results per task
  anim: false,
  viewers: {},        // {aseview: version | null}
  estimate: null,     // hessian force-call estimate for the current structure
};

/* ---------------- API ---------------- */
async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json", "X-MSP": "1"}, body: JSON.stringify(body),
  };
  const r = await fetch(path, opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

/* ---------------- helpers ---------------- */
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
const fmt = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toFixed(d);
function toXYZ(symbols, pos, comment = "") {
  return `${symbols.length}\n${comment}\n` + symbols.map((s, i) =>
    `${s.padEnd(2)} ${pos[i].map((v) => v.toFixed(8).padStart(14)).join(" ")}`).join("\n") + "\n";
}
function parseXYZ(text) {
  const lines = text.trim().split(/\r?\n/);
  let body = lines;
  if (/^\s*\d+\s*$/.test(lines[0])) body = lines.slice(2, 2 + parseInt(lines[0], 10));
  const symbols = [], pos = [];
  for (const ln of body) {
    const p = ln.trim().split(/[\s,]+/);
    if (p.length < 4) continue;
    symbols.push(p[0].replace(/[^A-Za-z]/g, "").replace(/^(.)(.?).*/, (m, a, b) => a.toUpperCase() + b.toLowerCase()));
    pos.push([+p[1], +p[2], +p[3]]);
  }
  return {symbols, pos};
}
function download(name, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], {type}));
  const a = el("a", {href: url, download: name});
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function log(msg, cls) {
  const box = $("log");
  const atBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 4;
  const line = el("div", cls ? {class: cls} : {}, msg);
  box.append(line);
  while (box.childNodes.length > 800) box.firstChild.remove();
  if (atBottom) box.scrollTop = box.scrollHeight;
}

/* ---------------- viewer ---------------- */
function initViewer() {
  if (typeof $3Dmol === "undefined") { $("viewer").textContent = "3Dmol.js failed to load"; return; }
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  state.viewer = $3Dmol.createViewer($("viewer"), {backgroundColor: dark ? "#1b1c1f" : "#ffffff"});
}
function showStructure(s, {keepView = false} = {}) {
  state.current = s;
  $("viewer-title").textContent = s.title || `${s.symbols.length} atoms`;
  const v = state.viewer;
  if (!v) return;
  stopAnimation();
  v.removeAllModels();
  const m = v.addModel(toXYZ(s.symbols, s.pos), "xyz");
  const atoms = m.selectedAtoms({});
  atoms.forEach((a, i) => {
    a.partialCharge = s.charges ? s.charges[i] : 0;
    a.properties = {...(a.properties || {}), index: i + 1, charge: s.charges ? s.charges[i] : null};
  });
  applyStyle();
  v.setHoverable({}, true, (atom, viewer) => {
    if (!atom.label) {
      const q = atom.properties && atom.properties.charge;
      atom.label = viewer.addLabel(`${atom.elem}${atom.properties.index}${q === null || q === undefined ? "" : `  q=${q.toFixed(3)}`}`,
        {position: atom, backgroundColor: "#333", backgroundOpacity: 0.8, fontSize: 11, fontColor: "white"});
    }
  }, (atom, viewer) => { if (atom.label) { viewer.removeLabel(atom.label); delete atom.label; } });
  if (!keepView) v.zoomTo();
  v.render();
}
function applyStyle() {
  const v = state.viewer, s = state.current;
  if (!v || !s) return;
  const byCharge = $("color-charge").checked && s.charges;
  $("charge-legend").hidden = !byCharge;
  if (byCharge) {
    const lim = Math.max(0.05, ...s.charges.map(Math.abs));
    $("q-min").textContent = (-lim).toFixed(2);
    $("q-max").textContent = `+${lim.toFixed(2)}`;
    const scheme = {prop: "partialCharge", gradient: new $3Dmol.Gradient.RWB(-lim, lim)};
    v.setStyle({}, {stick: {radius: 0.12, colorscheme: scheme}, sphere: {scale: 0.28, colorscheme: scheme}});
  } else {
    v.setStyle({}, {stick: {radius: 0.12, colorscheme: "Jmol"}, sphere: {scale: 0.25, colorscheme: "Jmol"}});
  }
  v.render();
}
function updateFrame(pos, label) {
  const s = state.current;
  if (!s || !state.viewer || pos.length !== s.symbols.length) return;
  showStructure({...s, pos, charges: null, title: label || s.title}, {keepView: true});
}
function animateMode(disp, label) {
  const v = state.viewer, s = state.current;
  if (!v || !s) return;
  showStructure(s, {keepView: true});
  const m = v.getModel();
  m.selectedAtoms({}).forEach((a, i) => { a.dx = disp[i][0]; a.dy = disp[i][1]; a.dz = disp[i][2]; });
  m.vibrate(12, 0.6, true);
  v.animate({loop: "backAndForth", interval: 60});
  state.anim = true;
  $("stop-anim").hidden = false;
  $("viewer-title").textContent = label;
  v.render();
}
/* Animate mode i of an IR result r ({symbols, pos, displacements, frequencies}) in the top viewer.
   The viewer shows that result's own geometry (each engine's minimum, or the bare solute). */
function showMode(r, i, who) {
  const f = r.frequencies[i];
  const label = `${who} · mode ${i + 1} · ${f < 0 ? `${fmt(-f, 1)}i` : fmt(f, 1)} cm⁻¹`;
  const c = state.current;
  const same = !!(c && c.symbols.length === r.symbols.length);
  showStructure({...(c || {}), symbols: r.symbols, pos: r.pos, charges: null, title: label}, {keepView: same});
  animateMode(r.displacements[i], label);
}
function stopAnimation() {
  if (state.anim && state.viewer) { state.viewer.stopAnimate(); state.anim = false; }
  $("stop-anim").hidden = true;
}

/* ---------------- engines & solvents ---------------- */
async function loadEngines() {
  try {
    const r = await api("/api/engines");
    state.engines = r.engines || [];
    state.viewers = r.viewers || {};
  } catch (e) { $("engine-status").textContent = `engines: ${e.message}`; return; }
  const box = $("engine-status");
  box.textContent = "";
  for (const e of state.engines) {
    box.append(el("span", {class: `eng ${e.available ? "on" : ""}`, title: e.available ? `${e.label}\n${e.python}` : e.reason || ""},
      el("span", {class: "dot"}), `${e.name}${e.available ? "" : " (missing)"}`));
  }
  const av = state.viewers.aseview;
  box.append(el("span", {class: `eng ${av ? "on" : ""}`, title: av ? `aseview ${av}: overlay of optimised structures (engine comparison)` :
    "aseview not installed: the optimisation comparison shows structures in the 3D viewer instead (see README)"}, el("span", {class: "dot"}), av ? "aseview" : "aseview (missing)"));
  const sel = $("ir-engine");
  sel.textContent = "";
  for (const e of state.engines) {
    const o = el("option", {value: e.name}, `${e.label}${e.available ? "" : " — not installed"}`);
    if (!e.available) o.disabled = true;
    sel.append(o);
  }
  const first = state.engines.find((e) => e.available);
  if (first) sel.value = first.name;
  updateDevices();
  if (typeof buildCompareChecks === "function") buildCompareChecks();
  const shellff = state.engines.find((e) => e.name === "shellff");
  const ok = shellff && shellff.available;
  $("run-opt").disabled = !ok; $("run-solv").disabled = !ok;
  if (!ok) log(`shellff unavailable: ${shellff ? shellff.reason : "unknown"}`, "err");
}
function updateDevices() {
  const e = state.engines.find((x) => x.name === $("ir-engine").value);
  const sel = $("ir-device");
  sel.textContent = "";
  for (const d of (e && e.devices.length ? e.devices : ["cpu"])) sel.append(el("option", {value: d}, d));
  sel.value = "cpu";
}
async function loadSolvents() {
  const r = await api("/api/solvents");
  state.solvents = r.solvents;
  renderSolvents();
}
function renderSolvents() {
  const q = $("solvent-filter").value.trim().toLowerCase();
  const sel = $("solvent");
  const keep = sel.value || "water";
  sel.textContent = "";
  for (const s of state.solvents) {
    const hay = `${s.name} ${s.formula} ${s.aliases.join(" ")}`.toLowerCase();
    if (q && !hay.includes(q)) continue;
    sel.append(el("option", {value: s.key}, `${s.name} · ${s.formula}${s.eps ? ` · ε ${s.eps}` : ""}`));
  }
  if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
  else if (sel.options.length) sel.selectedIndex = 0;
}

/* ---------------- structure ---------------- */
function structureSpec() {
  const st = {format: "xyz", text: $("xyz").value, charge: parseInt($("charge").value || "0", 10),
              spin: parseInt($("spin").value || "1", 10)};
  const c = state.current;
  if (c && c.fragment_ids && c.sourceText === st.text) {
    st.fragment_ids = c.fragment_ids; st.formal_charges = c.formal_charges;
    if (c.ref_pos) st.ref_pos = c.ref_pos;   // shellff intramolecular reference (clusters, optimised inputs)
  }
  return st;
}
async function checkStructure(quiet = false) {
  const info = $("structure-info");
  info.classList.remove("err");
  try {
    const prev0 = state.current;
    const frag = prev0 && prev0.sourceText === $("xyz").value ? prev0.fragment_ids : null;
    const r = await api("/api/structure", {text: $("xyz").value, charge: parseInt($("charge").value || "0", 10),
                                           spin: parseInt($("spin").value || "1", 10),
                                           fragment_ids: frag || undefined, shell_cutoff: +$("shell-cutoff").value || 3.5});
    state.estimate = r.hessian_estimate || null;
    updateEstimate();
    info.textContent = `${r.formula} · ${r.n_atoms} atoms · ${r.n_fragments} fragment(s) · charge ${r.charge >= 0 ? "+" : ""}${r.charge} · multiplicity ${r.spin}` +
      (r.notes.length ? ` · ${r.notes.join("; ")}` : "");
    const prev = state.current;
    const sameText = prev && prev.sourceText === $("xyz").value;
    showStructure({symbols: r.symbols, pos: r.pos, charges: sameText ? prev.charges : null,
                   fragment_ids: sameText ? prev.fragment_ids : null, formal_charges: sameText ? prev.formal_charges : null,
                   ref_pos: sameText ? prev.ref_pos : null, sourceText: $("xyz").value, title: `${r.formula} (input)`});
    return true;
  } catch (e) {
    info.textContent = e.message; info.classList.add("err");
    if (!quiet) log(`structure: ${e.message}`, "err");
    return false;
  }
}
function hessianScope() {
  const v = $("hess-scope").value, est = state.estimate;
  if (v !== "auto") return v;
  return est && est.full_force_calls / 6 > 40 ? "partial" : "full";
}
function updateEstimate() {
  const est = state.estimate, box = $("hess-est");
  if (!est) { box.textContent = ""; return; }
  const scope = hessianScope();
  const calls = scope === "partial" ? est.partial_force_calls : est.full_force_calls;
  const nDisp = calls / 6;
  box.textContent = `${scope === "partial" ? `solute + first shell: ${nDisp} atoms displaced (solute ${est.solute_atoms}, ` +
    `cutoff ${est.shell_cutoff} Å)` : `full Hessian: ${nDisp} atoms displaced`} · ${calls} force calls per engine` +
    ($("pre-opt").checked ? " + pre-optimisation" : "") + (est.has_solvent ? "" : " · single fragment (no solvent)");
  $("bare-solute").disabled = !est.has_solvent;
}
function irParams() {
  return {fwhm: +$("fwhm").value, step: +$("fd-step").value, optimize: $("pre-opt").checked,
          hessian: hessianScope(), shell_cutoff: +$("shell-cutoff").value};
}
function setInput(text, charge, spin, extra = {}) {
  $("xyz").value = text;
  if (charge !== undefined) $("charge").value = charge;
  if (spin !== undefined) $("spin").value = spin;
  const {symbols, pos} = parseXYZ(text);
  showStructure({symbols, pos, charges: extra.charges || null, fragment_ids: extra.fragment_ids || null,
                 formal_charges: extra.formal_charges || null, ref_pos: extra.ref_pos || null, sourceText: text, title: extra.title || `${symbols.length} atoms`});
}

/* ---------------- jobs ---------------- */
async function runJob(task, params) {
  if (state.job && !state.job.finished) { log("a job is already running; cancel it first", "err"); return; }
  if (!(await checkStructure())) return;
  const spec = {task, structure: structureSpec(), params};
  $("log").textContent = "";
  setBar(0);
  let r;
  try { r = await api("/api/jobs", spec); } catch (e) { log(`submit failed: ${e.message}`, "err"); return; }
  state.job = {id: r.id, task, spec, finished: false};
  $("cancel").disabled = false;
  setJobState("queued");
  const es = new EventSource(`/api/jobs/${r.id}/events`);
  state.es = es;
  const on = (type, fn) => es.addEventListener(type, (ev) => fn(JSON.parse(ev.data)));
  on("state", (d) => {
    setJobState(d.state);
    if (["done", "failed", "cancelled"].includes(d.state)) {
      es.close(); state.job.finished = true; $("cancel").disabled = true;
      if (d.state === "done") setBar(1);
    }
  });
  on("log", (d) => log(d.message, d.stream === "stderr" ? "dim" : undefined));
  on("progress", (d) => {
    if (d.fraction !== undefined) setBar(d.fraction);
    const parts = [d.stage];
    if (d.step !== undefined) parts.push(`step ${d.step}`);
    if (d.energy !== undefined) parts.push(`E ${fmt(d.energy, 5)} eV`);
    if (d.fmax !== undefined) parts.push(`fmax ${fmt(d.fmax, 4)}`);
    if (d.done !== undefined) parts.push(`${d.done}/${d.total}`);
    $("job-state").textContent = `running · ${parts.join(" · ")}`;
  });
  on("frame", (d) => {
    if (d.symbols) showStructure({symbols: d.symbols, pos: d.pos, charges: null, title: d.label}, {keepView: false});
    else updateFrame(d.pos, d.label);
  });
  on("error", (d) => { log(`error: ${d.message}`, "err"); if (d.stderr) log(d.stderr, "dim"); });
  on("result", (d) => handleResult(task, spec, d));
  es.onerror = () => { if (state.job && state.job.finished) es.close(); };
}
function syncCompareMode() {
  const on = $("cmp-mode").checked;
  $("cmp-box").hidden = !on;
  $("single-engine-row").hidden = on;
  $("run-sp").hidden = on;
  if ($("run-md-ir")) $("run-md-ir").hidden = on;
  $("run-opt").textContent = on ? "Optimise (compare)" : "Optimise";
  $("run-ir").textContent = on ? "IR (compare engines)" : "IR spectrum";
}
function setBar(f) { $("bar").style.width = `${Math.round(Math.max(0, Math.min(1, f)) * 100)}%`; }
function setJobState(s) {
  const e = $("job-state");
  e.textContent = s;
  e.className = `state ${s}`;
}

/* ---------------- results ---------------- */
function switchTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => { t.hidden = t.id !== `tab-${name}`; });
}
function kv(pairs) {
  const dl = el("dl", {class: "kv"});
  for (const [k, v] of pairs) if (v !== undefined && v !== null) dl.append(el("dt", {}, k), el("dd", {}, v));
  return dl;
}
function handleResult(task, spec, d) {
  state.last[task] = {spec, d};
  const summary = $("tab-summary");
  summary.textContent = "";
  const pairs = [["task", task], ["engine", d.engine], ["energy", d.energy !== undefined ? `${fmt(d.energy, 6)} eV` : null],
    ["max force", d.fmax !== undefined ? `${fmt(d.fmax, 4)} eV/Å` : null],
    ["dipole", d.dipole_debye !== undefined ? `${fmt(d.dipole_debye, 3)} D` : null],
    ["steps", d.steps], ["converged", d.converged === undefined ? null : String(d.converged)],
    ["elapsed", `${fmt(d.elapsed_s, 2)} s`]];
  summary.append(kv(pairs));
  if (task === "microsolvate") return showClusters(d);
  if (d.xyz) {
    const parsed = parseXYZ(d.xyz);
    const keep = task === "optimize" && d.xyz;
    if (keep) {
      $("xyz").value = d.xyz;
      const c = state.current;
      showStructure({symbols: parsed.symbols, pos: parsed.pos, charges: d.charges || null,
                     fragment_ids: d.fragment_ids || (c && c.fragment_ids), formal_charges: d.formal_charges || (c && c.formal_charges),
                     ref_pos: d.ref_pos || null, sourceText: d.xyz, title: `${task} result · ${fmt(d.energy, 5)} eV`});
    } else {
      showStructure({...state.current, symbols: parsed.symbols, pos: parsed.pos, charges: d.charges || null,
                     title: `${task} result · ${fmt(d.energy, 5)} eV`}, {keepView: true});
    }
  }
  if (task === "ir" || task === "md_ir") showIR(d, state.job && state.job.id);
  renderDownloads();
}
function showClusters(d) {
  const tab = $("tab-clusters");
  tab.textContent = "";
  tab.append(el("p", {class: "note"}, `${d.clusters.length} clusters · ${d.n_solvent} × ${d.solvent} · charge ${d.charge}. ` +
    "Interaction energy = E(cluster) − E(solute) − Σ E(solvent). Click a row to view; use it as input, or run the " +
    "engine comparison (engines ticked under Compare engines; IR settings from the Run card) directly on it."));
  const tbody = el("tbody");
  const best = d.clusters.length ? d.clusters[0].energy : 0;
  d.clusters.forEach((c, i) => {
    const tr = el("tr", {tabindex: "0"},
      el("td", {}, `#${c.rank}`), el("td", {}, c.n_atoms), el("td", {}, fmt(c.energy, 4)),
      el("td", {}, fmt((c.energy - best) * EV_TO_KCAL, 2)),
      el("td", {}, fmt(c.interaction_energy * EV_TO_KCAL, 2)), el("td", {}, fmt(c.interaction_energy, 4)),
      el("td", {class: "actions"},
        el("button", {type: "button", class: "ghost", onclick: (ev) => { ev.stopPropagation(); useCluster(c, d); }}, "use as input"),
        el("button", {type: "button", class: "ghost", title: "Use this cluster and compute IR with every ticked engine",
                      onclick: async (ev) => { ev.stopPropagation(); await useCluster(c, d); runCompare("ir"); }}, "IR (compare engines)"),
        el("button", {type: "button", class: "ghost", title: "Use this cluster and optimise it with every ticked engine",
                      onclick: async (ev) => { ev.stopPropagation(); await useCluster(c, d); runCompare("optimize"); }}, "Optimise (compare engines)")));
    const pick = () => {
      tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("sel"));
      tr.classList.add("sel");
      showStructure({symbols: c.symbols, pos: c.pos, charges: c.charges || null, fragment_ids: c.fragment_ids,
                     formal_charges: c.formal_charges, title: `cluster #${c.rank} · Eint ${fmt(c.interaction_energy * EV_TO_KCAL, 2)} kcal/mol`});
    };
    tr.addEventListener("click", pick);
    tr.addEventListener("keydown", (ev) => { if (ev.key === "Enter") pick(); });
    tbody.append(tr);
    if (i === 0) setTimeout(pick, 0);
  });
  tab.append(el("div", {class: "table-wrap"}, el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "cluster"), el("th", {}, "atoms"), el("th", {}, "E (eV)"),
      el("th", {}, "ΔE (kcal/mol)"), el("th", {}, "E_int (kcal/mol)"), el("th", {}, "E_int (eV)"), el("th", {}, ""))),
    tbody)));
  switchTab("clusters");
  renderDownloads();
}
async function useCluster(c, d) {
  setInput(c.xyz, d.charge, parseInt($("spin").value || "1", 10),
           {charges: c.charges, fragment_ids: c.fragment_ids, formal_charges: c.formal_charges, ref_pos: c.ref_pos,
            title: `cluster #${c.rank} (input)`});
  await checkStructure(true);
  log(`cluster #${c.rank} is now the input structure`);
}

/* ---------------- IR plot ---------------- */
function showIR(d, jobId) {
  const tab = $("ir-single");
  tab.textContent = "";
  state.irSingle = {d, jobId};
  if (typeof setIRView === "function") setIRView("single");
  if (!d.has_intensities) {
    tab.append(el("p", {class: "note"}, "This engine returned no dipole: frequencies only."));
  }
  const isMd = typeof d.hessian === "string" && d.hessian.startsWith("md_dacf");
  const head = isMd
    ? `${d.engine} · Dynamic DACF IR (${(d.ensemble || "nve").toUpperCase()} MD, ${d.steps} steps × ${d.dt_fs} fs, ⟨T⟩ ${fmt(d.mean_temperature_K, 1)} K${d.etot_std_meV_per_atom != null ? `, σ(E) ${fmt(d.etot_std_meV_per_atom, 3)} meV/atom` : ""}) · smoothing ${d.fwhm} cm⁻¹`
    : `${d.engine} · ${d.n_modes} modes (${d.hessian === "partial" ? `partial Hessian, ${d.active_atoms.length} atoms displaced` : d.linear ? "linear, 3N−5" : "3N−6"})` +
      (d.n_imaginary ? ` · ${d.n_imaginary} imaginary` : "") + ` · FWHM ${d.fwhm} cm⁻¹ · intensities normalised to the strongest band`;
  tab.append(el("p", {class: "note"}, head));
  if (d.has_intensities) tab.append(irPlot(d));
  if (isMd) {
    switchTab("ir");
    return;
  }
  const tbody = el("tbody");
  d.frequencies.forEach((f, i) => {
    const tr = el("tr", {tabindex: "0"}, el("td", {}, i + 1), el("td", {}, f < 0 ? `${fmt(-f, 1)}i` : fmt(f, 1)),
      el("td", {}, d.has_intensities ? fmt(d.intensity[i], 3) : "–"),
      el("td", {}, d.has_intensities ? fmt(d.intensity_km_mol[i], 1) : "–"), el("td", {}, fmt(d.reduced_masses[i], 3)));
    const go = () => {
      tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("sel"));
      tr.classList.add("sel");
      showMode(d, i, d.engine);
    };
    tr.addEventListener("click", go);
    tr.addEventListener("keydown", (ev) => { if (ev.key === "Enter") go(); });
    tbody.append(tr);
  });
  tab.append(el("div", {class: "table-wrap"}, el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "mode"), el("th", {}, "ν (cm⁻¹)"), el("th", {}, "I (norm.)"),
      el("th", {}, "I (km/mol)"), el("th", {}, "μ (amu)"))), tbody)));
  tab.append(el("p", {class: "note"}, `Click a mode or a band to animate it in the 3D viewer. km/mol values are the engine's raw |dμ/dQ|²; compare engines by the normalised column.`));
  switchTab("ir");
}
function irPlot(d) {
  const NS = "http://www.w3.org/2000/svg";
  const W = 760, H = 280, m = {l: 44, r: 14, t: 12, b: 38};
  const xs = d.spectrum.x, ys = d.spectrum.y;
  const xmax = xs[xs.length - 1], xmin = 0;
  const X = (v) => m.l + (xmax - v) / (xmax - xmin) * (W - m.l - m.r);   // high wavenumber on the left
  const Y = (v) => H - m.b - v * (H - m.t - m.b);
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "plot");
  svg.style.setProperty("--series-1", `var(--eng-${d.engine}, var(--series-1))`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "IR spectrum, normalised intensity against wavenumber");
  const mk = (tag, attrs, parent = svg) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    parent.append(e); return e;
  };
  const grid = mk("g", {class: "grid"});
  for (const v of [0.25, 0.5, 0.75, 1]) mk("line", {x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v)}, grid);
  const ax = mk("g", {class: "axis"});
  mk("line", {x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0)}, ax);
  const step = xmax > 3000 ? 500 : 250;
  for (let v = 0; v <= xmax; v += step) {
    mk("line", {x1: X(v), x2: X(v), y1: Y(0), y2: Y(0) + 4}, ax);
    mk("text", {x: X(v), y: Y(0) + 16, "text-anchor": "middle"}).textContent = v;
  }
  for (const v of [0, 0.5, 1]) mk("text", {x: m.l - 6, y: Y(v) + 4, "text-anchor": "end"}).textContent = v.toFixed(1);
  mk("text", {x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle"}).textContent = "Wavenumber (cm⁻¹)";
  mk("text", {x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})`}).textContent = "Normalised intensity";
  const sticks = [];
  d.frequencies.forEach((f, i) => {
    if (f <= 0 || d.intensity[i] <= 0) { sticks.push(null); return; }
    sticks.push(mk("line", {class: "stick", x1: X(f), x2: X(f), y1: Y(0), y2: Y(Math.max(d.intensity[i], 0.004))}));
  });
  let path = "";
  for (let i = 0; i < xs.length; i++) path += `${i ? "L" : "M"}${X(xs[i]).toFixed(1)},${Y(ys[i]).toFixed(1)}`;
  mk("path", {class: "curve", d: path});
  const cross = mk("line", {class: "cross", y1: m.t, y2: Y(0), x1: -10, x2: -10});
  const hit = mk("rect", {x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent"});
  const tip = $("tooltip");
  let hl = null;
  hit.addEventListener("pointermove", (ev) => {
    const pt = svg.createSVGPoint();
    pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const wn = xmax - (p.x - m.l) / (W - m.l - m.r) * (xmax - xmin);
    let best = -1, bd = Infinity;
    d.frequencies.forEach((f, i) => {
      if (f > 0 && Math.abs(f - wn) < bd) { bd = Math.abs(f - wn); best = i; }
    });
    const pxPerCm = (W - m.l - m.r) / (xmax - xmin);
    if (hl) hl.classList.remove("hl");
    tip.textContent = "";
    if (best >= 0 && bd * pxPerCm < 24) {
      const f = d.frequencies[best];
      cross.setAttribute("x1", X(f)); cross.setAttribute("x2", X(f));
      if (sticks[best]) { hl = sticks[best]; hl.classList.add("hl"); }
      tip.append(el("strong", {}, `${fmt(f, 1)} cm⁻¹`), el("br"),
        `intensity ${fmt(d.intensity[best], 3)} (${fmt(d.intensity_km_mol[best], 1)} km/mol)`, el("br"), `mode ${best + 1}`);
    } else {
      cross.setAttribute("x1", p.x); cross.setAttribute("x2", p.x);
      const j = Math.max(0, Math.min(xs.length - 1, Math.round((wn - xs[0]) / (xs[1] - xs[0]))));
      tip.append(el("strong", {}, `${fmt(wn, 0)} cm⁻¹`), el("br"), `broadened ${fmt(ys[j], 3)}`);
    }
    tip.hidden = false;
    tip.style.left = `${ev.clientX + 14}px`;
    tip.style.top = `${ev.clientY + 10}px`;
  });
  hit.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("x1", -10); cross.setAttribute("x2", -10); if (hl) hl.classList.remove("hl"); });
  hit.addEventListener("click", (ev) => {
    const rows = $("ir-single").querySelectorAll("tbody tr");
    const t = tip.textContent.match(/mode (\d+)/);
    if (t && rows[+t[1] - 1]) rows[+t[1] - 1].click();
  });
  return svg;
}

/* ---------------- downloads ---------------- */
function renderDownloads() {
  const tab = $("tab-downloads");
  tab.textContent = "";
  const box = el("div", {class: "dl"});
  const add = (label, fn) => box.append(el("button", {type: "button", class: "ghost", onclick: fn}, label));
  const c = state.current;
  if (c) add("Current structure (XYZ)", () => download("structure.xyz", toXYZ(c.symbols, c.pos, c.title || "")));
  const opt = state.last.optimize;
  if (opt) {
    add("Optimised structure (XYZ)", () => download("optimised.xyz", opt.d.xyz));
    if (opt.d.trajectory_xyz) add("Optimisation trajectory (multi-frame XYZ)", () => download("trajectory.xyz", opt.d.trajectory_xyz));
  }
  const ms = state.last.microsolvate;
  if (ms) {
    add("All clusters (multi-frame XYZ)", () => download(`clusters_${ms.d.solvent.replace(/\W+/g, "_")}.xyz`, ms.d.all_xyz));
    add("Cluster table (CSV)", () => download("clusters.csv", "rank,n_atoms,energy_eV,interaction_energy_eV,interaction_energy_kcal_mol\n" +
      ms.d.clusters.map((x) => `${x.rank},${x.n_atoms},${x.energy},${x.interaction_energy},${(x.interaction_energy * EV_TO_KCAL).toFixed(4)}`).join("\n") + "\n", "text/csv"));
  }
  const ir = state.last.ir;
  if (ir) {
    add("IR geometry (XYZ)", () => download("ir_geometry.xyz", ir.d.xyz));
    if (ir.d.spectrum) add("Broadened spectrum (CSV)", () => download(`ir_${ir.d.engine}_spectrum.csv`,
      "wavenumber_cm-1,intensity_normalised\n" + ir.d.spectrum.x.map((x, i) => `${x},${ir.d.spectrum.y[i]}`).join("\n") + "\n", "text/csv"));
    add("Modes (CSV)", () => download(`ir_${ir.d.engine}_modes.csv`, "mode,frequency_cm-1,intensity_normalised,intensity_km_mol\n" +
      ir.d.frequencies.map((f, i) => `${i + 1},${f},${ir.d.intensity ? ir.d.intensity[i] : ""},${ir.d.intensity_km_mol ? ir.d.intensity_km_mol[i] : ""}`).join("\n") + "\n", "text/csv"));
  }
  const mdir = state.last.md_ir;
  if (mdir) {
    if (mdir.d.trajectory_xyz) add("MD trajectory (multi-frame XYZ)", () => download("md_trajectory.xyz", mdir.d.trajectory_xyz));
    if (mdir.d.spectrum) add("MD DACF IR spectrum (CSV)", () => download(`md_dacf_ir_${mdir.d.engine}.csv`,
      "wavenumber_cm-1,intensity_normalised\n" + mdir.d.spectrum.x.map((x, i) => `${x},${mdir.d.spectrum.y[i]}`).join("\n") + "\n", "text/csv"));
  }
  if (typeof compareDownloads === "function") compareDownloads(add);
  for (const [task, v] of Object.entries(state.last)) {
    add(`Recipe: ${task} (JSON)`, () => download(`recipe_${task}.json`, JSON.stringify(v.spec, null, 2), "application/json"));
  }
  tab.append(box.childNodes.length ? box : el("p", {class: "note"}, "Nothing to download yet."));
}

/* ---------------- wiring ---------------- */
function wire() {
  const ex = $("example");
  for (const k of Object.keys(EXAMPLES)) ex.append(el("option", {value: k}, k));
  ex.addEventListener("change", () => {
    const e = EXAMPLES[ex.value];
    if (e) { setInput(e[2], e[0], e[1], {title: `${ex.value} (input)`}); checkStructure(true); }
    ex.value = "";
  });
  $("upload").addEventListener("change", async (ev) => {
    const f = ev.target.files[0];
    if (!f) return;
    if (f.size > 2e6) { log("file too large (max 2 MB)", "err"); return; }
    setInput(await f.text());
    checkStructure();
    ev.target.value = "";
  });
  $("check").addEventListener("click", () => checkStructure());
  $("solvent-filter").addEventListener("input", renderSolvents);
  $("ir-engine").addEventListener("change", updateDevices);
  $("color-charge").addEventListener("change", applyStyle);
  $("stop-anim").addEventListener("click", () => { stopAnimation(); if (state.current) showStructure(state.current, {keepView: true}); });
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("run-opt").addEventListener("click", () => {
    if ($("cmp-mode").checked) runCompare("optimize");
    else runJob("optimize", {engine: "shellff", fmax: 0.05});
  });
  $("cmp-mode").addEventListener("change", syncCompareMode);
  for (const id of ["hess-scope", "pre-opt"]) $(id).addEventListener("change", updateEstimate);
  $("shell-cutoff").addEventListener("change", () => checkStructure(true));
  $("run-solv").addEventListener("click", () => {
    if (!$("solvent").value) { log("pick a solvent", "err"); return; }
    runJob("microsolvate", {solvent: $("solvent").value, n_solvent: +$("n-solvent").value, seed: +$("seed").value,
                            beam: +$("beam").value, n_out: 8});
  });
  $("run-ir").addEventListener("click", () => {
    if ($("cmp-mode").checked) runCompare("ir");
    else if ($("bare-solute").checked && !$("bare-solute").disabled) runCompare("ir", [$("ir-engine").value]);
    else runJob("ir", {engine: $("ir-engine").value, device: $("ir-device").value, ...irParams()});
  });
  if ($("run-md-ir")) $("run-md-ir").addEventListener("click", () => {
    runJob("md_ir", {engine: $("ir-engine").value, device: $("ir-device").value, optimize: $("pre-opt").checked, fwhm: +$("fwhm").value, steps: 1200, dt_fs: 0.5, temp_k: 300.0});
  });
  $("run-sp").addEventListener("click", () => runJob("singlepoint", {engine: $("ir-engine").value, device: $("ir-device").value}));
  $("cancel").addEventListener("click", async () => {
    if (!state.job) return;
    const path = state.job.group ? `/api/compare/${state.job.group}/cancel` : `/api/jobs/${state.job.id}/cancel`;
    try { await api(path, {}); log("cancel requested"); } catch (e) { log(e.message, "err"); }
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  initViewer();
  wire();
  setInput(EXAMPLES.water[2], 0, 1, {title: "water (input)"});
  loadSolvents().catch((e) => log(`solvents: ${e.message}`, "err"));
  await loadEngines();
});
