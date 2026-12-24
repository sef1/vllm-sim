/* Copyright (c) 2025 The vLLM-Sim authors
 * SPDX-License-Identifier: GPL-3.0-only */
/* PredSim UI */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const SERIES = () => [1, 2, 3, 4, 5, 6, 7, 8].map((i) => css(`--series-${i}`));
const fmt = (v, d = 2) => (v == null || !isFinite(v) ? "–" : Number(v).toLocaleString(undefined, {
  minimumFractionDigits: d, maximumFractionDigits: d }));

const state = { options: null, runs: [], run: null, sweeps: [], compare: [], cmpColor: {},
  distMetric: "ttft", cmpMetric: "ttft", cache: {} };
const charts = {};

// ------------------------------------------------------------------ charts
function chart(id, cfg) {
  if (charts[id]) charts[id].destroy();
  const text = css("--text-secondary"), grid = css("--grid");
  Chart.defaults.color = text;
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  const base = {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "nearest", intersect: false },
    plugins: {
      legend: { display: (cfg.data.datasets || []).length > 1, position: "top", align: "start",
        labels: { boxWidth: 10, boxHeight: 10, usePointStyle: true, pointStyle: "rectRounded" } },
      tooltip: { backgroundColor: css("--surface-1"), titleColor: css("--text-primary"),
        bodyColor: css("--text-primary"), borderColor: css("--border"), borderWidth: 1 },
    },
    scales: {},
  };
  const opts = deepMerge(base, cfg.options || {});
  for (const ax of Object.values(opts.scales)) {
    ax.grid = Object.assign({ color: grid, drawTicks: false }, ax.grid || {});
    ax.border = { display: false };
    ax.ticks = Object.assign({ padding: 6 }, ax.ticks || {});
  }
  charts[id] = new Chart(document.getElementById(id), { ...cfg, options: opts });
  return charts[id];
}
function deepMerge(a, b) {
  const out = { ...a };
  for (const [k, v] of Object.entries(b)) {
    out[k] = v && typeof v === "object" && !Array.isArray(v) && a[k] && typeof a[k] === "object"
      ? deepMerge(a[k], v) : v;
  }
  return out;
}
const lineDs = (label, data, color, extra = {}) => ({ label, data, borderColor: color,
  backgroundColor: color, borderWidth: 2, pointRadius: 0, pointHoverRadius: 4, tension: 0, ...extra });
const barDs = (label, data, color, extra = {}) => ({ label, data, backgroundColor: color,
  borderColor: css("--surface-1"), borderWidth: 1, borderRadius: 3, borderSkipped: "start", ...extra });
const linAxis = (title, extra = {}) => ({ type: "linear", title: { display: !!title, text: title }, ...extra });

// ------------------------------------------------------------------ API
const api = async (url, opts) => {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
  return r.json();
};
const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body) });
async function getRun(id) {
  if (!state.cache[id]) state.cache[id] = await api(`/api/runs/${id}`);
  return state.cache[id];
}

// ------------------------------------------------------------------ tabs
$$(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  render(name);
}
function render(name) {
  if (["results", "telemetry", "cost"].includes(name)) {
    const has = !!state.run;
    $$(`#tab-${name} [data-empty]`).forEach((e) => (e.hidden = has));
    $$(`#tab-${name} [data-content]`).forEach((e) => (e.hidden = !has));
    if (!has) return;
    const real = isReal(state.run);
    if (name === "cost") {
      $$(`#tab-cost [data-real]`).forEach((e) => (e.hidden = !real));
      $$(`#tab-cost [data-content]`).forEach((e) => (e.hidden = real));
      if (real) return;
    }
    ({ results: renderResults, telemetry: renderTelemetry, cost: renderCost })[name](state.run);
  } else if (name === "compare") renderCompare();
  else if (name === "sweep") renderSweep();
}
const activeTab = () => $(".tab.active").dataset.tab;
const isReal = (r) => (r.source || "sim") === "real";
// One name per device for sim and real runs (older real runs stored the nvidia-smi name).
const GPU_NAMES = { A6000: "Nvidia_A6000", A100: "Nvidia_A100", H800: "Nvidia_H800", H20: "Nvidia_H20" };
const devLabel = (dev) => {
  const k = Object.keys(GPU_NAMES).find((n) => String(dev).includes(n));
  return (k ? GPU_NAMES[k] : String(dev)).replace("_", " ");
};
const badge = (r) => `<span class="badge ${isReal(r) ? "real" : ""}">${isReal(r) ? "REAL" : "SIM"}</span>`;

// ------------------------------------------------------------------ configure
function formConfig() {
  const f = $("#config-form"), cfg = {};
  for (const el of f.elements) {
    if (!el.name) continue;
    if (el.type === "checkbox") cfg[el.name] = el.checked;
    else if (el.type === "number") { if (el.value !== "") cfg[el.name] = Number(el.value); }
    else cfg[el.name] = el.value;
  }
  return cfg;
}
function renderDeviceCard() {
  const d = state.options.devices.find((x) => x.value === $("#device-select").value);
  if (!d) return;
  $("#device-card").innerHTML = `
    <span>Memory</span><b>${fmt(d.memory_gb, 0)} GB</b>
    <span>FP16 dense</span><b>${fmt(d.tflops_fp16, 1)} TFLOPS</b>
    <span>HBM bandwidth</span><b>${fmt(d.hbm_gbps, 0)} GB/s</b>
    <span>Intra / inter-node (bidir.)</span><b>${fmt(d.intra_gbps, 0)} / ${fmt(d.inter_gbps, 0)} GB/s</b>`;
}
// ------------------------------------------------------------ workloads
const workload = (key) => (state.options.workloads || []).find((w) => w.key === key);
function renderWorkloads() {
  const sel = $("#dataset-select"), cur = sel.value || "random";
  sel.innerHTML = state.options.workloads.map((w) => `<option value="${w.key}">${w.label}` +
    `${w.available ? "" : w.downloading ? " (downloading…)" : ` (not downloaded, ${w.size})`}</option>`).join("");
  sel.value = workload(cur) ? cur : "random";
  syncDatasetFields();
}
function syncDatasetFields() {
  const w = workload($("#dataset-select").value) || { kind: "random", available: true };
  $$(".random-only").forEach((e) => (e.hidden = w.kind !== "random"));
  const btn = $("#dataset-download");
  btn.hidden = w.available;
  btn.disabled = !!w.downloading;
  btn.textContent = w.downloading ? "Downloading…" : "Download";
  $("#dataset-note").textContent = w.error ? w.error
    : w.kind === "random" ? "" : `${w.description} Source: huggingface.co/datasets/${w.source}` +
      (w.available ? " (on this machine)." : `; download once to this machine (${w.size}).`);
}
async function refreshWorkloads() {
  state.options.workloads = await api("/api/workloads");
  renderWorkloads();
  return state.options.workloads;
}
// Download workload `key` (if needed) and wait until it is on this machine.
async function downloadWorkload(key) {
  await post(`/api/workloads/${encodeURIComponent(key)}/download`, {});
  for (;;) {
    const w = (await refreshWorkloads()).find((x) => x.key === key);
    if (!w || w.available) return true;
    if (w.error) { setStatus(`${w.label}: ${w.error}`); return false; }
    setStatus(`Downloading ${w.label} (${w.size})…`);
    await new Promise((r) => setTimeout(r, 2000));
  }
}
// Before a run: a missing workload is downloaded if the user agrees.
async function ensureWorkload() {
  const w = workload($("#dataset-select").value);
  if (!w || w.available) return true;
  if (!confirm(`${w.label} is not on this machine yet. Download it now (${w.size})?`)) return false;
  const ok = await downloadWorkload(w.key);
  if (ok) setStatus(`${w.label} downloaded.`);
  return ok;
}

$("#config-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (await ensureWorkload()) await launch("/api/run", { ...formConfig(), mode: "sim" });
});
$("#real-btn").addEventListener("click", async () => {
  if (await ensureWorkload()) launch("/api/run", { ...formConfig(), mode: "real" });
});
$("#both-btn").addEventListener("click", async () => {
  if (await ensureWorkload()) launch("/api/run", { ...formConfig(), mode: "both" });
});
$("#dataset-download").addEventListener("click", async () => {
  const key = $("#dataset-select").value;
  try {
    if (await downloadWorkload(key)) setStatus(`${workload(key).label} downloaded.`);
  } catch (err) { setStatus(`Download failed: ${err.message}`); }
});
const RUN_BTNS = ["#run-btn", "#real-btn", "#both-btn", "#sweep-btn"];
const setBusy = (busy) => {
  state.busy = busy;
  RUN_BTNS.forEach((b) => ($(b).disabled = busy));
  $("#server-stop-btn").disabled = busy;
  $("#measure-btn").disabled = busy;
  $("#cancel-btn").hidden = !busy;
  if (!busy) refreshGpus(); // re-enables Real / Both if this hardware is here
};

// ------------------------------------------------------------------ hardware on this machine
// One form drives both sides: the chosen device is simulated, and, if this machine has it,
// the same model / engine / workload run on its real GPUs.
const localGpus = (dev) => (state.gpus || []).filter((g) => g.device === dev);
function realProblem(f, local, n) {
  const dev = f.device.value;
  if (!local.length) return `${dev.replace("_", " ")} is not on this machine: simulation only.`;
  if (Number(f.nodes.value || 1) !== 1 || Number(f.npus_per_node.value || 0) !== local.length)
    return `To also run it for real, the topology must match this machine (1 node × ${local.length} devices).`;
  if (n > local.length) return `TP × PP = ${n}, but this machine has ${local.length} devices.`;
  return null;
}
function renderLocalHw() {
  const f = $("#config-form"), dev = f.device.value, local = localGpus(dev);
  const n = Number(f.tp.value || 1) * Number(f.pp.value || 1), box = $("#local-hw");
  const problem = realProblem(f, local, n);
  let sel = f.real_gpus.value.split(",").filter((x) => x !== "").map(Number);
  const valid = sel.length === n && sel.every((i) => local.some((g) => g.index === i));
  if (!valid && local.length >= n) // default: the least-loaded GPUs
    sel = [...local].sort((a, b) => a.mem_used_mb - b.mem_used_mb).slice(0, n).map((g) => g.index).sort((a, b) => a - b);
  f.real_gpus.value = local.length >= n ? sel.join(",") : "";
  const canReal = !problem;
  if (!state.busy) ["#real-btn", "#both-btn"].forEach((b) => ($(b).disabled = !canReal));
  $("#real-note").textContent = canReal ? `Real runs use GPU ${f.real_gpus.value} of this machine.` : problem;
  if (!local.length) { box.innerHTML = `<span class="warn">${escapeHtml(problem)}</span>`; return; }
  const fix = problem && n <= local.length
    ? ` <button type="button" class="small" id="match-hw">Match this machine</button>` : "";
  box.innerHTML = `<span class="${problem ? "warn" : "muted"}">${problem ? escapeHtml(problem) + fix
      : `This machine has ${local.length} of them. GPU(s) for real runs (click to change; it is shared):`}</span>` +
    (problem ? "" : local.map((g) => `<button type="button" data-i="${g.index}" class="${sel.includes(g.index) ? "on" : ""}">
      <span>GPU ${g.index}</span>
      <span class="${g.mem_used_mb > 2000 ? "busy" : ""}">${fmt(g.mem_used_mb / 1024, 1)} / ${fmt(g.mem_total_mb / 1024, 0)} GB used · ${fmt(g.util, 0)}%</span>
    </button>`).join(""));
  const match = $("#match-hw");
  if (match) match.addEventListener("click", () => {
    f.nodes.value = 1; f.npus_per_node.value = local.length; renderLocalHw(); schedulePlacement();
  });
  $$("#local-hw button[data-i]").forEach((b) => b.addEventListener("click", () => {
    const i = Number(b.dataset.i);
    let cur = sel.filter((x) => x !== i);
    if (!sel.includes(i)) cur = [...cur, i].slice(-n);
    if (cur.length === n) { f.real_gpus.value = cur.sort((a, b) => a - b).join(","); renderLocalHw(); }
  }));
}
async function refreshGpus() {
  try { state.gpus = await api("/api/gpus"); } catch { /* keep the last list */ }
  renderLocalHw();
}
function applyCalibration() {
  // GPU profile of the device + the chosen host CPU profile (editable below).
  const f = $("#config-form"), dev = f.device.value, o = state.options;
  const gpu = o.gpu_profiles[dev];
  for (const [k, v] of Object.entries({ ...o.gpu_default, ...(gpu ? gpu.values : {}) })) f.elements[k].value = v;
  $("#calib-device").textContent = dev.replace("_", " ");
  $("#calib-gpu-note").textContent = gpu
    ? `(${gpu.description || "fitted"})`
    : "(no GPU profile for this device yet: roofline defaults)";
  applyHostProfile();
}
const isAutoName = (n) => n.startsWith("auto-");
function hostProfileOf(name) {
  // "auto" is this machine's measured profile (null until measured).
  const o = state.options;
  if (name === "auto") return o.auto_profile ? o.host_profiles[o.auto_profile] : null;
  return o.host_profiles[name] || o.host_profiles.none;
}
function renderHostSelect() {
  const o = state.options, hp = o.host_profiles, sel = $("#host-select");
  const cur = sel.value || "auto";
  const cpu = o.local_cpu ? o.local_cpu.replace(/\(R\)|\(TM\)|CPU|@.*$/g, "").replace(/\s+/g, " ").trim() : "this CPU";
  const fitted = Object.keys(hp).filter((n) => n !== "none" && !isAutoName(n)).sort();
  const label = (n) => {
    const p = hp[n], f = p.fitted || {};
    return `${p.cpu ? p.cpu.replace(/\s+/g, " ") : n}: fitted on ${f.host || "?"}${f.gpu ? ` with ${f.gpu.replace("_", " ")}` : ""}`;
  };
  sel.innerHTML =
    `<option value="auto">Auto: this machine (${cpu})${o.auto_profile ? "" : ", measured on first run"}</option>` +
    fitted.map((n) => `<option value="${n}">${escapeHtml(label(n))}</option>`).join("") +
    `<option value="none">None: GPU time only</option>`;
  sel.value = [...sel.options].some((x) => x.value === cur) ? cur : "auto";
}
function applyHostProfile() {
  const f = $("#config-form"), o = state.options, name = f.host_profile.value;
  const host = hostProfileOf(name);
  for (const k of Object.keys(o.host_profiles.none.values)) {
    f.elements[k].value = host ? (host.values[k] ?? 0) : "";
    f.elements[k].placeholder = host ? "" : "measured";
  }
  $("#calib-host").textContent = name === "auto" ? `auto (${o.auto_name})` : name;
  const fitted = host && host.fitted ? host.fitted : {};
  let status;
  if (name === "auto" && !host) {
    status = "Not measured yet: the next simulation first measures this machine's CPU " +
      "(no-op vLLM server, no GPU needed, about 4 minutes), then reuses it.";
  } else if (name === "auto") {
    status = `Measured on this machine ${(fitted.created || "").replace("T", " ")} ` +
      `(vLLM ${fitted.vllm || "?"}, ${fitted.model || "?"}, no GPU).`;
  } else if (name === "none") {
    status = "No API-server costs: TTFT and E2E then miss HTTP, tokenization and streaming.";
  } else {
    status = host.description || "";
  }
  $("#host-status").textContent = status;
  $("#calib-host-note").textContent = host && host.cpu ? `(${host.cpu})` : "";
  $("#measure-btn").hidden = name !== "auto";
  renderHostWarning();
}
function renderHostWarning() {
  // A real run always uses this machine's CPU: say so when the sim models another one.
  const f = $("#config-form"), o = state.options, name = f.host_profile.value;
  const note = $("#host-note");
  if (!note) return;
  const local = name === "auto" || (o.local_host_profile && name === o.local_host_profile);
  note.textContent = local ? "" :
    `Real runs use this machine's CPU (${o.local_cpu || "unknown"}); the simulator models "${name}".`;
}
async function refreshProfiles() {
  try { Object.assign(state.options, await api("/api/profiles")); } catch { return; }
  renderHostSelect();
  applyHostProfile();
}
async function measureHost() {
  const cfg = formConfig();
  try {
    await post("/api/measure-host", { model: cfg.model, device: cfg.device });
    setBusy(true);
    setStatus("Measuring this machine's CPU…", 0);
  } catch (e) { $("#error-box").textContent = String(e.message || e); $("#error-box").hidden = false; }
}
async function loadServer(adopt = false) {
  let s;
  try { s = await api("/api/server"); } catch { return; }
  if (adopt && s.running) $("#config-form").real_gpus.value = s.config.gpus; // reuse it
  $("#server-stop-btn").hidden = !s.running;
  const left = s.idle_stop_in == null ? ""
    : ` Stops if unused for ${Math.max(1, Math.ceil(s.idle_stop_in / 60))} more min.`;
  $("#server-status").textContent = s.running
    ? `vLLM server up: ${s.config.model.split("/").pop()} on GPU ${s.config.gpus} (pid ${s.pid}).${left}`
    : s.idle_stopped ? "vLLM server stopped after being unused (frees the GPUs)." : "";
}
setInterval(() => { if (!document.hidden) loadServer(); }, 30000);
$("#server-stop-btn").addEventListener("click", async () => {
  setStatus("Stopping the vLLM server…");
  try { await post("/api/server/stop", {}); setStatus("vLLM server stopped."); }
  catch (err) { setStatus(`Could not stop: ${err.message}`); }
  loadServer(); refreshGpus();
});
$("#estimate-btn").addEventListener("click", async () => {
  setStatus("Estimating…");
  try {
    const rows = await post("/api/estimate", formConfig());
    const cols = [["batch_size", "Batch", 0], ["TTFT", "TTFT (ms)", 2], ["TBT", "TBT (ms)", 2],
      ["throughput_decode", "Decode seq/s", 1], ["prefill_memory", "Prefill mem (GB)", 1],
      ["memory_error", "Memory check", null]];
    $("#estimate-table").innerHTML = `<tr>${cols.map((c) => `<th>${c[1]}</th>`).join("")}</tr>` +
      rows.map((r) => `<tr>${cols.map((c) => `<td>${c[2] == null ? (r[c[0]] || "ok") :
        fmt(r[c[0]], c[2])}</td>`).join("")}</tr>`).join("");
    $("#estimate-box").hidden = false;
    setStatus("Estimate ready.");
  } catch (err) { setStatus(`Estimate failed: ${err.message}`); }
});
$("#cancel-btn").addEventListener("click", () => post("/api/cancel", {}));

async function launch(url, body) {
  $("#error-box").hidden = true;
  try {
    await post(url, body);
    setBusy(true);
    setStatus(body.mode === "real" ? "Preparing the real run…" : "Starting engine…", 0);
  } catch (err) { setStatus(`Could not start: ${err.message}`); }
}
function setStatus(text, frac) {
  $("#status-text").textContent = text;
  if (frac != null) $("#progress-bar").style.width = `${Math.round(frac * 100)}%`;
}

// ------------------------------------------------------------------ socket
const socket = io();
const PHASE = { sim: "Simulating", real: "Real vLLM", measure: "Measuring this machine's CPU" };
socket.on("progress", (p) => setStatus(p.phase === "measure"
  ? `${PHASE.measure}: test ${p.done}/${p.total}`
  : `${PHASE[p.phase] || "Running"}: ${p.done}/${p.total} requests finished`, p.done / p.total));
socket.on("phase", (p) => { setStatus(`${PHASE[p.phase] || p.phase}…`, 0); if (p.phase === "real") loadServer(); });
socket.on("log", (l) => setStatus(l.text));
socket.on("server", () => { loadServer(); refreshGpus(); });
socket.on("finished", async (r) => {
  setBusy(false);
  loadServer();
  await refreshProfiles(); // a run may have measured this machine's CPU first
  if (!r.ok) {
    await loadRuns();
    setStatus(r.error === "cancelled" ? "Cancelled." : "Failed.", 0);
    if (r.error === "cancelled") return;
    $("#error-box").textContent = r.error || "unknown error";
    $("#error-box").hidden = false;
    return;
  }
  setStatus(r.kind === "measure" ? "Measured this machine's CPU." : "Done.", 1);
  if (r.kind === "measure") return;
  await loadRuns();
  if (r.kind === "run" && r.mode === "both" && r.ids.sim && r.ids.real) {
    state.compare = [r.ids.sim, r.ids.real];
    state.cmpColor = { [r.ids.sim]: 0, [r.ids.real]: 1 };
    renderCompareList();
    await selectRun(r.ids.real);
    showTab("compare");
  } else if (r.kind === "run" && r.id) { await selectRun(r.id); showTab("results"); }
  if (r.kind === "sweep") { await loadSweeps(r.id); showTab("sweep"); }
});

// ------------------------------------------------------------------ runs
async function loadRuns() {
  state.runs = await api("/api/runs");
  const sel = $("#run-select");
  const cur = state.run?.id;
  sel.innerHTML = state.runs.length ? state.runs.map((r) =>
    `<option value="${r.id}">${isReal(r) ? "[REAL] " : ""}${r.created.replace("T", " ")} · ${escapeHtml(r.label)}</option>`).join("")
    : `<option value="">No runs yet</option>`;
  if (cur) sel.value = cur;
  renderCompareList();
}
async function selectRun(id) {
  if (!id) return;
  state.run = await getRun(id);
  $("#run-select").value = id;
  render(activeTab());
}
$("#run-select").addEventListener("change", (e) => selectRun(e.target.value));
const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;",
  ">": "&gt;", '"': "&quot;" })[c]);

// ------------------------------------------------------------------ results
const METRIC_LABEL = { ttft: "TTFT", tpot: "TPOT", itl: "ITL", e2el: "E2E latency" };
function metricValues(run, m) {
  if (m === "itl") return run.itl.map((x) => x * 1000);
  const key = { ttft: "ttft", tpot: "tpot", e2el: "latency" }[m];
  return run.requests.filter((r) => r.finish != null && (m !== "tpot" || r.output_len > 1))
    .map((r) => r[key] * 1000);
}
function cdfPoints(vals, maxPts = 400) {
  const s = [...vals].sort((a, b) => a - b), n = s.length;
  if (!n) return [];
  const step = Math.max(1, Math.floor(n / maxPts)), pts = [];
  for (let i = 0; i < n; i += step) pts.push({ x: s[i], y: ((i + 1) / n) * 100 });
  pts.push({ x: s[n - 1], y: 100 });
  return pts;
}
function kpiTiles(el, items) {
  el.innerHTML = items.map(([k, v, u]) =>
    `<div class="kpi"><div class="k">${k}</div><div class="v">${v}<span class="u">${u || ""}</span></div></div>`).join("");
}
function renderResults(run) {
  const m = run.metrics, s = run.summary, c = run.config, st = c.settings;
  const real = isReal(run);
  $("#results-title").innerHTML = badge(run) + escapeHtml(run.label);
  $("#results-sub").textContent = `${c.model} on ${st.tp * st.pp} × ${devLabel(st.device)} (TP ${st.tp}, PP ${st.pp}) · ` +
    `${c.num_prompts} prompts · rate ${c.request_rate === null || c.request_rate === Infinity ? "∞" : c.request_rate} req/s · ` +
    `KV capacity ${fmt(c.kv_capacity_tokens, 0)} tokens · ` +
    (real ? `measured on a real vLLM server in ${fmt(s.sim_duration_s, 2)} s`
      : `simulated ${fmt(s.sim_duration_s, 2)} s in ${fmt(s.wall_seconds, 2)} s wall`);
  $("#pct-title").textContent = `Latency percentiles (ms, ${real ? "measured" : "simulated time"})`;
  const tiles = [
    ["Request throughput", fmt(m.request_throughput), "req/s"],
    ["Output throughput", fmt(m.output_throughput, 0), "tok/s"],
    ["Mean TTFT", fmt(m.mean_ttft_ms), "ms"], ["p99 TTFT", fmt(m.p99_ttft_ms), "ms"],
    ["Mean TPOT", fmt(m.mean_tpot_ms), "ms"], ["p99 TPOT", fmt(m.p99_tpot_ms), "ms"],
    ["Mean E2E", fmt(m.mean_e2el_ms / 1000), "s"],
    ["Completed", `${m.completed}`, `/ ${m.completed + m.failed}`],
    ["Preemptions", `${s.num_preemptions}`, ""],
    ["Peak KV usage", fmt(s.peak_kv_usage * 100, 1), "%"],
    ["Prefix-cache hits", fmt(s.prefix_cache_hit_rate * 100, 1), "%"],
  ];
  if (m.request_goodput) tiles.splice(2, 0, ["Goodput", fmt(m.request_goodput), "req/s"]);
  kpiTiles($("#kpis"), tiles);

  const pcts = Object.keys(m).filter((k) => /^p[\d.]+_ttft_ms$/.test(k)).map((k) => k.split("_")[0]);
  const cols = ["mean", "median", ...pcts];
  $("#pct-table").innerHTML = `<tr><th>Metric</th>${cols.map((x) => `<th>${x}</th>`).join("")}</tr>` +
    ["ttft", "tpot", "itl", "e2el"].map((k) =>
      `<tr><td>${METRIC_LABEL[k]}</td>${cols.map((x) => `<td>${fmt(m[`${x}_${k}_ms`])}</td>`).join("")}</tr>`).join("");
  renderDistribution(run);
  const pl = c.placement;
  $("#results-placement-wrap").hidden = !(pl && pl.stages);
  if (pl && pl.stages) renderPlacement($("#results-placement"), pl);
}
function renderDistribution(run) {
  const mk = state.distMetric, vals = metricValues(run, mk), [c1] = SERIES();
  chart("c-cdf", { type: "line", data: { datasets: [lineDs(METRIC_LABEL[mk], cdfPoints(vals), c1,
    { stepped: true })] }, options: { scales: { x: linAxis(`${METRIC_LABEL[mk]} (ms)`),
    y: linAxis("% of requests", { min: 0, max: 100 }) },
    plugins: { tooltip: { callbacks: { label: (t) => `${fmt(t.parsed.y, 1)}% ≤ ${fmt(t.parsed.x)} ms` } } } } });
  const h = histogram(vals, 40);
  chart("c-hist", { type: "bar", data: { labels: h.labels, datasets: [barDs("Requests", h.counts, c1,
    { categoryPercentage: 1, barPercentage: 0.95 })] }, options: { scales: {
    x: { title: { display: true, text: `${METRIC_LABEL[mk]} (ms)` }, ticks: { maxTicksLimit: 8 } },
    y: linAxis(mk === "itl" ? "tokens" : "requests", { beginAtZero: true }) } } });
}
function histogram(vals, bins) {
  if (!vals.length) return { labels: [], counts: [] };
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi === lo) hi = lo + 1;
  const w = (hi - lo) / bins, counts = new Array(bins).fill(0);
  for (const v of vals) counts[Math.min(bins - 1, Math.floor((v - lo) / w))]++;
  return { labels: counts.map((_, i) => fmt(lo + (i + 0.5) * w, 1)), counts };
}
$$("#dist-metric button").forEach((b) => b.addEventListener("click", () => {
  state.distMetric = b.dataset.m;
  $$("#dist-metric button").forEach((x) => x.classList.toggle("on", x === b));
  if (state.run) renderDistribution(state.run);
}));

// ------------------------------------------------------------------ telemetry
const SUM_KEYS = ["busy", "prefill_tokens", "decode_tokens", "gen_tokens", "preempted", "finished",
  "attn_proj", "attn_core", "ffn", "norms", "embedding", "lm_head", "tp_comm", "pp_comm"];
/** Merge adjacent time bins (sums for counts, means for levels) so bars stay readable. */
function rebin(S, n = 80) {
  const k = Math.max(1, Math.ceil(S.length / n)), out = [];
  for (let i = 0; i < S.length; i += k) {
    const g = S.slice(i, i + k), b = { t: g.reduce((a, x) => a + x.t, 0) / g.length };
    for (const key of SUM_KEYS) b[key] = g.reduce((a, x) => a + (x[key] || 0), 0);
    out.push(b);
  }
  return out;
}
/** Average levels over windows of >= minWidth seconds. Real runs sample /metrics only
 * every 0.25 s, so finer bins alternate between 0 and bursts. */
function smooth(S, minWidth) {
  if (S.length < 2) return S;
  const w = S[1].t - S[0].t, k = Math.max(1, Math.round(minWidth / w)), out = [];
  if (k === 1) return S;
  for (let i = 0; i < S.length; i += k) {
    const g = S.slice(i, i + k), avg = (f) => g.reduce((a, x) => a + (x[f] || 0), 0) / g.length;
    out.push({ ...g[0], t: avg("t"), running: avg("running"), waiting: avg("waiting"),
      kv_usage: Math.max(...g.map((x) => x.kv_usage || 0)), gen_throughput: avg("gen_throughput"),
      preempted: g.reduce((a, x) => a + (x.preempted || 0), 0) });
  }
  return out;
}
const SMOOTH_S = 1.0;
/** Y-axis top for a KV-usage chart (%): fit the peak instead of a fixed 0-100, since light
 * loads use only a few % of the cache and would draw as a flat line at 0. */
function kvAxisMax(peakPct) {
  if (!(peakPct > 0)) return 1;
  const raw = Math.min(100, peakPct * 1.15), mag = 10 ** Math.floor(Math.log10(raw));
  return Math.min(100, [1, 2, 2.5, 5, 10].find((m) => m * mag >= raw) * mag);
}
function renderTelemetry(run) {
  const real = isReal(run), S = real ? smooth(run.series, SMOOTH_S) : run.series, col = SERIES();
  $$("#tab-telemetry .sim-only").forEach((e) => (e.hidden = real));
  $("#telemetry-note").textContent = real
    ? "Sampled from the server's /metrics endpoint every 0.25 s, aggregated into bins."
    : "Time series over simulated time, aggregated into bins.";
  const xAxis = linAxis(real ? "time (s)" : "simulated time (s)", { min: 0, max: run.summary.sim_duration_s });
  const pts = (f) => S.map((b) => ({ x: b.t, y: f(b) }));
  chart("c-reqs", { type: "line", data: { datasets: [
    lineDs("Running", pts((b) => b.running), col[0]), lineDs("Waiting", pts((b) => b.waiting), col[1])] },
    options: { scales: { x: xAxis, y: linAxis("requests", { beginAtZero: true }) } } });
  chart("c-kv", { type: "line", data: { datasets: [lineDs("KV usage", pts((b) => b.kv_usage * 100), col[0],
    { fill: { target: "origin" }, backgroundColor: col[0] + "22" })] },
    options: { scales: { x: xAxis, y: linAxis("%", { min: 0,
      max: kvAxisMax(Math.max(0, ...S.map((b) => (b.kv_usage || 0) * 100))) }) } } });
  const B = rebin(S), labels = B.map((b) => fmt(b.t, 2));
  chart("c-batch", { type: "bar", data: { labels, datasets: [
    barDs("Prefill tokens", B.map((b) => b.prefill_tokens), col[0], { stack: "t", borderWidth: 0.5, borderRadius: 0 }),
    barDs("Decode tokens", B.map((b) => b.decode_tokens), col[1], { stack: "t", borderWidth: 0.5, borderRadius: 0 })] },
    options: { scales: { x: { stacked: true, title: { display: true, text: "simulated time (s)" },
      ticks: { maxTicksLimit: 8 } }, y: linAxis("tokens", { stacked: true, beginAtZero: true }) } } });
  chart("c-thr", { type: "line", data: { datasets: [lineDs("Generation", pts((b) => b.gen_throughput), col[0])] },
    options: { scales: { x: xAxis, y: linAxis("tok/s", { beginAtZero: true }) } } });
  chart("c-util", { type: "line", data: { datasets: [lineDs("Busy", pts((b) => Math.min(100, b.utilization * 100)), col[0])] },
    options: { scales: { x: xAxis, y: linAxis("%", { min: 0, max: 100 }) } } });
  chart("c-preempt", { type: "bar", data: { labels, datasets: [barDs("Preemptions", B.map((b) => b.preempted), col[0])] },
    options: { scales: { x: { title: { display: true, text: real ? "time (s)" : "simulated time (s)" }, ticks: { maxTicksLimit: 8 } },
      y: linAxis("count", { beginAtZero: true, ticks: { precision: 0 } }) } } });
}

// ------------------------------------------------------------------ cost
const GROUPS = [["attn_proj", "Attention projections"], ["attn_core", "Attention (KV)"],
  ["ffn", "FFN / MoE"], ["norms", "Norms & residuals"], ["embedding", "Embedding"],
  ["lm_head", "LM head"], ["tp_comm", "TP communication"], ["pp_comm", "PP transfer"]];
function renderCost(run) {
  const col = SERIES(), t = run.cost.totals, busy = run.cost.busy_seconds || 1e-12, b = run.cost.bound;
  const inf = (b.compute + b.memory) || 1e-12;
  kpiTiles($("#cost-kpis"), [
    ["Device busy time", fmt(busy, 3), "s"],
    ["Busy fraction", fmt(run.summary.busy_fraction * 100, 1), "%"],
    ["Engine steps", `${run.summary.num_steps}`, ""],
    ["Compute-bound share", fmt(b.compute / inf * 100, 1), "%"],
    ["Memory-bound share", fmt(b.memory / inf * 100, 1), "%"],
    ["Communication share", fmt((t.tp_comm + t.pp_comm) / busy * 100, 1), "%"],
  ]);
  const sorted = GROUPS.map(([k, l]) => [l, t[k] || 0]).sort((a, z) => z[1] - a[1]);
  chart("c-cost-total", { type: "bar", data: { labels: sorted.map((x) => x[0]), datasets: [barDs("Time",
    sorted.map((x) => x[1]), col[0])] }, options: { indexAxis: "y", scales: {
    x: linAxis("seconds", { beginAtZero: true }), y: { grid: { display: false } } },
    plugins: { tooltip: { callbacks: { label: (c) => `${fmt(c.parsed.x, 4)} s (${fmt(c.parsed.x / busy * 100, 1)}%)` } } } } });
  const S = rebin(run.series);
  chart("c-cost-time", { type: "bar", data: { labels: S.map((x) => fmt(x.t, 2)),
    datasets: GROUPS.map(([k, l], i) => barDs(l, S.map((x) => x[k] || 0), col[i], { stack: "c",
      borderWidth: 0, borderRadius: 0 })) },
    options: { scales: { x: { stacked: true, title: { display: true, text: "simulated time (s)" },
      ticks: { maxTicksLimit: 8 } }, y: linAxis("device seconds", { stacked: true, beginAtZero: true }) },
      plugins: { legend: { display: true } } } });
  const reqs = run.requests.filter((r) => r.finish != null).slice(0, 40);
  const seg = (f) => reqs.map((r) => f(r));
  chart("c-timeline", { type: "bar", data: { labels: reqs.map((r) => r.id), datasets: [
    barDs("Queue", seg((r) => [r.arrival, r.arrival + (r.queued_time || 0)]), col[3], { borderSkipped: false }),
    barDs("Prefill", seg((r) => [r.arrival + (r.queued_time || 0), r.first_token]), col[0], { borderSkipped: false }),
    barDs("Decode", seg((r) => [r.first_token, r.finish]), col[1], { borderSkipped: false })] },
    options: { indexAxis: "y", scales: { x: linAxis("simulated time (s)", { min: 0 }),
      y: { stacked: true, grid: { display: false } } },
      plugins: { tooltip: { callbacks: { label: (c) => {
        const [a, z] = c.raw; return `${c.dataset.label}: ${fmt((z - a) * 1000)} ms`; } } } } } });
}

// ------------------------------------------------------------------ compare
function renderCompareList() {
  $("#compare-list").innerHTML = state.runs.map((r) => `<li><input type="checkbox" value="${r.id}"
    ${state.compare.includes(r.id) ? "checked" : ""}><div><div>${badge(r)}${escapeHtml(r.label)}</div>
    <div class="meta">${r.created.replace("T", " ")} · ${fmt(r.kpi.output_throughput, 0)} tok/s ·
    TTFT ${fmt(r.kpi.mean_ttft_ms, 1)} ms</div></div></li>`).join("");
  $$("#compare-list input").forEach((cb) => cb.addEventListener("change", () => {
    if (cb.checked) {
      if (state.compare.length >= 6) { cb.checked = false; return; }
      state.compare.push(cb.value);
      const used = new Set(Object.values(state.cmpColor));
      if (state.cmpColor[cb.value] == null) state.cmpColor[cb.value] = [0, 1, 2, 3, 4, 5].find((i) => !used.has(i));
    } else {
      state.compare = state.compare.filter((x) => x !== cb.value);
      delete state.cmpColor[cb.value];
    }
    renderCompare();
  }));
}
$("#refresh-runs").addEventListener("click", loadRuns);
async function renderCompare() {
  const has = state.compare.length > 0;
  $("#compare-empty").hidden = has;
  $("#compare-content").hidden = !has;
  if (!has) return;
  const runs = await Promise.all(state.compare.map(getRun)), col = SERIES();
  const color = (r) => col[state.cmpColor[r.id]];
  // % difference of every other run against the first selected real run (else none).
  const ref = runs.find(isReal);
  $("#compare-note").hidden = !(ref && runs.length > 1);
  if (ref) $("#compare-note").textContent = `Percentages: difference from the real run "${ref.label}" ` +
    "(positive = higher than real).";
  const num = (v) => (typeof v === "number" && isFinite(v) ? v : null);
  const M = (key, d = 2, scale = 1) => [(r) => num(r.metrics[key]) == null ? null : r.metrics[key] * scale, d];
  const S = (key, d = 0, scale = 1) => [(r) => num(r.summary[key]) == null ? null : r.summary[key] * scale, d];
  const qp = (r) => (num(r.metrics.server_mean_queue_ms) != null && num(r.metrics.server_mean_prefill_ms) != null
    ? r.metrics.server_mean_queue_ms + r.metrics.server_mean_prefill_ms : null);
  const text = [["Source", (r) => (isReal(r) ? "real vLLM" : "simulator")],
    ["Device", (r) => `${r.config.settings.tp * r.config.settings.pp}× ${devLabel(r.config.settings.device)}`],
    ["TP / PP", (r) => `${r.config.settings.tp} / ${r.config.settings.pp}`],
    ["Request rate", (r) => r.config.request_rate ?? "∞"], ["Prompts", (r) => r.config.num_prompts]];
  const numeric = [["Duration (s)", ...M("duration")], ["Req/s", ...M("request_throughput")],
    ["Output tok/s", ...M("output_throughput", 0)], ["Goodput (req/s)", ...M("request_goodput")],
    ["Mean TTFT (ms)", ...M("mean_ttft_ms")], ["p50 TTFT (ms)", ...M("median_ttft_ms")], ["p99 TTFT (ms)", ...M("p99_ttft_ms")],
    ["Mean TPOT (ms)", ...M("mean_tpot_ms")], ["p99 TPOT (ms)", ...M("p99_tpot_ms")],
    ["Mean ITL (ms)", ...M("mean_itl_ms")], ["p99 ITL (ms)", ...M("p99_itl_ms")],
    ["Mean E2E (s)", ...M("mean_e2el_ms", 2, 1 / 1000)], ["p99 E2E (s)", ...M("p99_e2el_ms", 2, 1 / 1000)],
    ["Engine queue+prefill (ms)", qp, 2], ["Engine decode (ms)", ...M("server_mean_decode_ms")],
    ["Peak running", ...S("peak_running")], ["Peak waiting", ...S("peak_waiting")],
    ["Preemptions", ...S("num_preemptions")], ["Peak KV (%)", ...S("peak_kv_usage", 1, 100)],
    ["Prefix-cache hits (%)", ...S("prefix_cache_hit_rate", 1, 100)]];
  const cell = (f, d, r) => {
    const v = f(r), base = ref && r !== ref ? f(ref) : null;
    const dl = v != null && base ? `<span class="delta">${v >= base ? "+" : ""}${fmt((v - base) / Math.abs(base) * 100, 1)}%</span>` : "";
    return `<td>${fmt(v, d)}${dl}</td>`;
  };
  $("#compare-table").innerHTML = `<tr><th></th>${runs.map((r) => `<th><span class="swatch" style="background:${color(r)}"></span>${badge(r)}${escapeHtml(r.label)}</th>`).join("")}</tr>` +
    text.map(([k, f]) => `<tr><td>${k}</td>${runs.map((r) => `<td>${f(r)}</td>`).join("")}</tr>`).join("") +
    numeric.filter(([, f]) => runs.some((r) => f(r) != null))
      .map(([k, f, d]) => `<tr><td>${k}</td>${runs.map((r) => cell(f, d, r)).join("")}</tr>`).join("");
  const mk = state.cmpMetric;
  chart("c-cmp-cdf", { type: "line", data: { datasets: runs.map((r) => lineDs(r.label,
    cdfPoints(metricValues(r, mk)), color(r), { stepped: true })) },
    options: { scales: { x: linAxis(`${METRIC_LABEL[mk]} (ms)`), y: linAxis("% of requests", { min: 0, max: 100 }) },
      plugins: { legend: { display: true } } } });
  chart("c-cmp-thr", { type: "bar", data: { labels: runs.map((r) => r.label), datasets: [barDs("Output tok/s",
    runs.map((r) => r.metrics.output_throughput), runs.map(color))] },
    options: { indexAxis: "y", scales: { x: linAxis("tok/s", { beginAtZero: true }), y: { grid: { display: false } } } } });
  const tMax = Math.max(...runs.map((r) => r.summary.sim_duration_s || 0));
  // Same smoothing window for every run, so a sim and a real run are drawn alike.
  const smoothW = runs.some(isReal) ? SMOOTH_S : 0;
  const over = (id, f, unit, extraY = {}) => chart(id, { type: "line", data: { datasets: runs.map((r) =>
    lineDs(r.label, smooth(r.series, smoothW).map((b) => ({ x: b.t, y: f(b) })), color(r))) },
    options: { scales: { x: linAxis("time (s)", { min: 0, max: tMax }), y: linAxis(unit, { beginAtZero: true, ...extraY }) },
      plugins: { legend: { display: true } } } });
  over("c-cmp-running", (b) => b.running, "requests");
  over("c-cmp-waiting", (b) => b.waiting, "requests");
  over("c-cmp-kv", (b) => b.kv_usage * 100, "%",
    { max: kvAxisMax(Math.max(0, ...runs.flatMap((r) => (r.series || []).map((b) => (b.kv_usage || 0) * 100)))) });
  over("c-cmp-gen", (b) => b.gen_throughput, "tok/s");
}
$$("#cmp-metric button").forEach((b) => b.addEventListener("click", () => {
  state.cmpMetric = b.dataset.m;
  $$("#cmp-metric button").forEach((x) => x.classList.toggle("on", x === b));
  renderCompare();
}));

// ------------------------------------------------------------------ sweep
$("#sweep-btn").addEventListener("click", async () => {
  if (await ensureWorkload()) launch("/api/sweep", { ...formConfig(),
    sweep_param: $("#sweep-param").value, sweep_values: $("#sweep-values").value });
});
async function loadSweeps(selectId) {
  state.sweeps = await api("/api/sweeps");
  $("#sweep-select").innerHTML = state.sweeps.map((s) =>
    `<option value="${s.id}">${s.created.replace("T", " ")} · ${s.param} = ${s.values.join(", ")}</option>`).join("");
  if (selectId) $("#sweep-select").value = selectId;
}
$("#sweep-select").addEventListener("change", renderSweep);
function renderSweep() {
  const s = state.sweeps.find((x) => x.id === $("#sweep-select").value) || state.sweeps[0];
  $("#sweep-empty").hidden = !!s;
  $("#sweep-content").hidden = !s;
  if (!s) return;
  const col = SERIES(), P = s.points, numeric = P.every((p) => !isNaN(Number(p.value)));
  const xv = (p) => (numeric ? Number(p.value) : p.value);
  const xAxis = numeric ? linAxis(s.param) : { type: "category", title: { display: true, text: s.param } };
  const series = (label, f, c) => lineDs(label, P.map((p) => ({ x: xv(p), y: f(p) })), c, { pointRadius: 4 });
  const labels = numeric ? undefined : P.map((p) => p.value);
  chart("c-sw-thr", { type: "line", data: { labels, datasets: [series("Output tok/s", (p) => p.metrics.output_throughput, col[0])] },
    options: { scales: { x: xAxis, y: linAxis("tok/s", { beginAtZero: true }) } } });
  chart("c-sw-ttft", { type: "line", data: { labels, datasets: [series("p50", (p) => p.metrics.median_ttft_ms, col[0]),
    series("p99", (p) => p.metrics.p99_ttft_ms, col[1])] }, options: { scales: { x: xAxis, y: linAxis("ms", { beginAtZero: true }) } } });
  chart("c-sw-tpot", { type: "line", data: { labels, datasets: [series("p50", (p) => p.metrics.median_tpot_ms, col[0]),
    series("p99", (p) => p.metrics.p99_tpot_ms, col[1])] }, options: { scales: { x: xAxis, y: linAxis("ms", { beginAtZero: true }) } } });
  chart("c-sw-curve", { type: "line", data: { datasets: [lineDs(`${s.param} sweep`, P.map((p) => ({
    x: p.metrics.output_throughput, y: p.metrics.p99_tpot_ms, v: p.value })), col[0], { pointRadius: 4 })] },
    options: { scales: { x: linAxis("output tok/s", { beginAtZero: true }), y: linAxis("p99 TPOT (ms)", { beginAtZero: true }) },
      plugins: { tooltip: { callbacks: { label: (c) => `${s.param}=${c.raw.v}: ${fmt(c.parsed.x, 0)} tok/s, ${fmt(c.parsed.y)} ms` } } } } });
}

// ------------------------------------------------------------------ placement
// Stage identity uses the fixed categorical order; stages beyond 8 fall back to a
// neutral (never a cycled hue) and are told apart by their "S<n>" labels.
const stageColor = (s) => (s < 8 ? SERIES()[s] : css("--text-muted"));
const gb = (v) => (v >= 100 ? fmt(v, 0) : v >= 10 ? fmt(v, 1) : fmt(v, 2));
const compact = (v) => (v >= 1e6 ? `${fmt(v / 1e6, 1)}M` : v >= 1e3 ? `${fmt(v / 1e3, 1)}k` : fmt(v, 0));

function memBar(m) {
  if (!m) return "";
  const pct = (x) => `${Math.max(0, (x / m.hbm) * 100).toFixed(2)}%`;
  if (m.error) {
    return `<div class="membar"><span class="mem-x" style="width:100%"></span></div>`;
  }
  return `<div class="membar"><span class="mem-w" style="width:${pct(m.weights)}"></span>` +
    `<span class="mem-r" style="width:${pct(m.reserve)}"></span>` +
    `<span class="mem-k" style="width:${pct(m.kv)}"></span></div>`;
}

function renderPlacement(el, p) {
  if (!p) { el.innerHTML = ""; return; }
  if (!p.stages) {
    el.innerHTML = `<ul class="pl-notes">${(p.errors || []).map((e) =>
      `<li class="err">${escapeHtml(e)}</li>`).join("")}</ul>`;
    return;
  }
  const { tp, pp, npus_per_node: npn, nodes } = p;
  const used = tp * pp, errors = p.errors || [];
  const maxLen = p.max_model_len;
  const kvTok = p.kv_capacity_tokens;
  const summary = [
    p.params_b != null ? `<span><b>${fmt(p.params_b, 1)}B</b> params</span>` : "",
    `<span>TP <b>${tp}</b> × PP <b>${pp}</b> = <b>${used}</b> devices on <b>${p.nodes_used}</b> of ${nodes} node(s)</span>`,
    `<span><b>${fmt(p.hbm_gb, 0)} GB</b> per device</span>`,
    p.moe ? `<span>MoE <b>${p.moe.experts}</b> experts, top-${p.moe.top_k}, on ${p.moe.moe_layers} layers · ` +
      (p.moe.ep > 1 ? `<b>EP ${p.moe.ep}</b>: ${p.moe.experts_per_device} whole experts / device`
        : `${p.moe.experts} × ${p.moe.expert_slice}-wide slices / device`) + `</span>` : "",
    kvTok != null && !errors.length ? `<span>KV capacity <b>${compact(kvTok)}</b> tokens` +
      (maxLen ? ` (<b>${fmt(kvTok / maxLen, 1)}</b> × max_model_len ${fmt(maxLen, 0)})` : "") + `</span>` : "",
  ].join("");

  const legend = `<div class="pl-legend">` +
    p.stages.map((_, s) => s < 8 || s === pp - 1
      ? `<span><i style="background:${stageColor(s)}"></i>Stage ${s}</span>` : "").join("") +
    `<span><i class="mem-w"></i>Weights</span><span><i class="mem-r"></i>Activation reserve</span>` +
    `<span><i class="mem-k"></i>KV cache</span><span><i style="box-shadow:inset 0 0 0 1px var(--border)"></i>Unused (1 − gpu_memory_utilization)</span>` +
    (errors.length ? `<span><i class="mem-x"></i>Does not fit</span>` : "") + `</div>`;

  // Pipeline strip: one chip per stage, links marked by the interconnect they use.
  const chip = (st, s) => {
    const extras = [st.has_embedding ? "embedding" : "", st.has_lm_head ? "lm_head" : ""].filter(Boolean);
    const tpWhere = st.tp_nodes > 1 ? `TP across ${st.tp_nodes} nodes` : tp > 1 ? `TP within a node` : "no TP";
    return `<div class="pl-stage" style="--stage:${stageColor(s)}">` +
      `<div class="t">Stage ${s} · layers ${st.layers[0]}–${st.layers[1]}</div>` +
      `<div class="d">${st.num_layers} layers${extras.length ? ` + ${extras.join(", ")}` : ""}</div>` +
      `<div class="d">${gb(st.weight_gb)} GB weights / device · ${tpWhere}</div></div>`;
  };
  const link = (inter) => `<div class="pl-link ${inter ? "inter" : ""}">` +
    `<span>${inter ? "inter-node" : "intra-node"}</span><div class="line"></div>` +
    `<span>${fmt(inter ? p.inter_gbps : p.intra_gbps, 0)} GB/s</span></div>`;
  // Each link travels with the stage it feeds, so a wrapped row never ends in a dangling arrow.
  const pipeline = `<div class="pl-pipeline">` + p.stages.map((st, s) =>
    `<div class="pl-hop">${s > 0 ? link(p.pp_boundary_inter_node[s - 1]) : ""}${chip(st, s)}</div>`).join("") +
    `</div>`;

  // Node grid: device d sits on node d / npn; ranks are TP-innermost.
  const devTile = (d) => {
    if (d >= used) return `<div class="pl-dev idle" data-tip="Device ${d}\nidle"><div class="id">idle</div></div>`;
    const s = Math.floor(d / tp), r = d % tp, st = p.stages[s], m = st.memory;
    let tip = `Device ${d} (node ${Math.floor(d / npn)})\nPP stage ${s}, TP rank ${r}\n` +
      `layers ${st.layers[0]}–${st.layers[1]}`;
    if (m) {
      tip += `\n\nWeights ${gb(m.weights)} GB\nActivation reserve ${gb(m.reserve)} GB\n` +
        (m.error ? `Does not fit: needs ${gb(m.weights + m.reserve)} of ${gb(m.usable)} GB usable`
          : `KV cache ${gb(m.kv)} GB (${compact(m.kv_tokens)} tokens)\nUnused ${gb(m.hbm - m.usable)} GB`);
    } else tip += `\nWeights ${gb(st.weight_gb)} GB`;
    return `<div class="pl-dev ${m && m.error ? "oom" : ""}" style="--stage:${stageColor(s)}" ` +
      `data-tip="${escapeHtml(tip)}"><div class="id">S${s} · r${r}</div>${memBar(m)}</div>`;
  };
  const devCols = npn <= 4 ? npn : Math.min(8, Math.ceil(npn / 2)); // 8 devices -> 2 rows of 4
  const nodeBox = (n) => {
    const devs = [...Array(npn).keys()].map((i) => n * npn + i);
    const busy = devs.filter((d) => d < used).length;
    const stages = [...new Set(devs.filter((d) => d < used).map((d) => Math.floor(d / tp)))];
    return `<div class="pl-node ${busy ? "" : "idle"}"><div class="pl-node-h"><b>Node ${n}</b>` +
      `<span>${busy}/${npn} used${stages.length ? ` · stage${stages.length > 1 ? "s" : ""} ${stages.join(", ")}` : ""}</span></div>` +
      `<div class="pl-devs" style="--cols:${devCols}">${devs.map(devTile).join("")}</div></div>`;
  };
  const shown = Math.min(nodes, Math.max(p.nodes_used, 1) + 1);
  const nodesHtml = `<div class="pl-nodes">${[...Array(shown).keys()].map(nodeBox).join("")}` +
    (nodes > shown ? `<div class="pl-node idle"><div class="pl-node-h"><b>+${nodes - shown} more node(s)</b><span>idle</span></div></div>` : "") +
    `</div>`;

  // Notes: what the layout means for communication, then errors.
  const notes = [];
  p.stages.forEach((st, s) => {
    if (st.tp_nodes > 1) notes.push(["warn", `Stage ${s}: the TP group spans ${st.tp_nodes} nodes ` +
      `(${st.tp_per_node} devices each), so every all-reduce also crosses the ${fmt(p.inter_gbps, 0)} GB/s inter-node link.`]);
  });
  const interPP = p.pp_boundary_inter_node.filter(Boolean).length;
  if (interPP) notes.push(["", `${interPP} of ${pp - 1} pipeline boundaries cross nodes (${fmt(p.inter_gbps, 0)} GB/s per direction); ` +
    `the rest use the ${fmt(p.intra_gbps, 0)} GB/s intra-node link.`]);
  if (tp > 1 && !p.stages.some((st) => st.tp_nodes > 1))
    notes.push(["", `All TP groups stay inside one node (${fmt(p.intra_gbps, 0)} GB/s per direction).`]);
  const w = p.stages.map((st) => st.weight_gb);
  if (pp > 1 && Math.max(...w) > 1.15 * Math.min(...w))
    notes.push(["", `Per-device weights are uneven across stages (${w.map(gb).join(" / ")} GB): ` +
      `the first and last stages also hold the embedding and LM head.`]);
  if (p.moe && p.moe.ep === 1 && tp > 1)
    notes.push(["", `MoE experts are TP-sharded: every device runs all ${p.moe.experts} experts on a ` +
      `${p.moe.expert_slice}-wide slice and touches every routed (token, expert) pair. ` +
      `Expert parallelism instead places ${Math.ceil(p.moe.experts / tp)} whole experts per device.`]);
  errors.forEach((e) => notes.push(["err", e]));
  const notesHtml = notes.length ? `<ul class="pl-notes">${notes.map(([c, t]) =>
    `<li class="${c}">${escapeHtml(t)}</li>`).join("")}</ul>` : "";

  el.innerHTML = `<div class="pl-summary">${summary}</div>${legend}${pipeline}${nodesHtml}${notesHtml}`;
}

let placementTimer = null, placementSeq = 0;
function schedulePlacement() {
  clearTimeout(placementTimer);
  placementTimer = setTimeout(updatePlacement, 250);
}
async function updatePlacement() {
  const cfg = formConfig(), seq = ++placementSeq;
  if (!cfg.model) return;
  $("#pl-status").textContent = "Updating…";
  try {
    const p = await post("/api/placement", cfg);
    if (seq !== placementSeq) return; // a newer request is in flight
    renderPlacement($("#config-placement"), p);
    $("#pl-status").textContent = p.errors && p.errors.length
      ? "This layout cannot run: see below." : "Hover a device for its memory breakdown.";
  } catch (err) {
    if (seq === placementSeq) $("#pl-status").textContent = `Could not compute placement: ${err.message}`;
  }
}

// Shared hover tooltip for [data-tip] elements.
(function tooltips() {
  const tip = $("#tip");
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.dataset.tip;
    tip.hidden = false;
  });
  document.addEventListener("mousemove", (e) => {
    if (tip.hidden) return;
    const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    const y = e.clientY + 14 + tip.offsetHeight > window.innerHeight
      ? e.clientY - tip.offsetHeight - 10 : e.clientY + 14;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${y}px`;
  });
})();

// ------------------------------------------------------------------ init
(async function init() {
  state.options = await api("/api/options");
  $("#model-list").innerHTML = state.options.models.map((m) => `<option value="${m}">`).join("");
  $("#config-form").model.value = state.options.models[0];
  state.gpus = state.options.gpus;
  const here = (d) => state.gpus.filter((g) => g.device === d).length;
  const local = state.options.devices.find((d) => here(d.value));
  const defDev = local ? local.value : "Nvidia_H800";
  $("#device-select").innerHTML = state.options.devices.map((d) =>
    `<option value="${d.value}" ${d.value === defDev ? "selected" : ""}>${d.value.replace("_", " ")}` +
    `${here(d.value) ? ` (on this machine ×${here(d.value)})` : ""}</option>`).join("");
  renderWorkloads();
  renderHostSelect();
  $("#host-select").addEventListener("change", applyHostProfile);
  $("#measure-btn").addEventListener("click", measureHost);
  $("#device-select").addEventListener("change", () => { renderDeviceCard(); applyCalibration(); renderLocalHw(); });
  ["tp", "pp", "nodes", "npus_per_node"].forEach((k) =>
    $("#config-form").elements[k].addEventListener("input", renderLocalHw));
  applyCalibration();
  $("#dataset-select").addEventListener("change", syncDatasetFields);
  renderDeviceCard();
  syncDatasetFields();
  loadServer(true).then(renderLocalHw);
  const PL_FIELDS = ["model", "device", "nodes", "npus_per_node", "tp", "pp",
    "gpu_memory_utilization", "max_model_len", "expert_parallel"];
  $("#config-form").addEventListener("input", (e) => {
    if (PL_FIELDS.includes(e.target.name)) schedulePlacement();
  });
  $("#config-form").addEventListener("change", (e) => {
    if (PL_FIELDS.includes(e.target.name)) schedulePlacement();
  });
  updatePlacement();
  await loadRuns();
  await loadSweeps();
  if (state.runs.length) await selectRun(state.runs[0].id);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => render(activeTab()));
})();
