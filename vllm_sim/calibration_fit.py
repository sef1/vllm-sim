# Copyright (c) 2025 The vLLM-Sim authors
# SPDX-License-Identifier: GPL-3.0-only
"""Fit a GPU profile and a host (CPU) profile to `calibrate_serving probe` runs.

Real-GPU fit (`fit`), staged so each stage identifies few parameters from
the probes that isolate them (every probe set starts with a discarded warm-up,
so engine start-up is excluded):

1. Frontend latency (host): client TTFT minus the engine's own queue + prefill
   time (vLLM's server-side histograms) on one-request-at-a-time probes,
   linear in the prompt length.
2. Decode (GPU): median ITL of closed-loop decode probes at batch 1..96 and one
   long-context probe, on two or more model sizes. Weight streaming grows with
   the model, the GPU worker's per-step overhead does not, so the two separate.
   Cost-model step times are computed directly; the overhead terms are solved
   by least squares.
3. Prefill (GPU): server-side prefill time of the one-at-a-time probes gives
   compute efficiency and the slow first step after an idle period.
4. API-server queueing (host): burst probes, simulated end to end.
5. Streaming cost per output token (host): load and decode probes, simulated.

Host-only fit (`fit_auto`): the same frontend stages (1, 4, 5) on a no-op
server that busy-waits each step's priced time (no GPU). The simulator prices
steps with the same cost model, so the remaining difference is the host.
"""
from __future__ import annotations

import datetime as _dt
import itertools
import json
import math
import socket
from pathlib import Path

from vllm_sim import driver  # noqa: F401  (sets PREDSIM env before vLLM is imported)
from vllm_sim import cli
from vllm_sim.calibration import (GPU_DEFAULT, GPU_KEYS, HOST_KEYS, HOST_NONE, auto_name,
                                  cache_dir, clear_cache, gpu_calibration)
from vllm_sim.cost_model import CostModel
from vllm_sim.settings import SimSettings


# --------------------------------------------------------------------- data
def load_probes(out: Path) -> list[dict]:
    rows = []
    for line in (out / "probes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        run = json.loads((out / "runs" / f"{r['run_id']}.json").read_text())
        r["seed"] = run["config"]["seed"]
        rows.append(r)
    return rows


def _by(rows, server, model=None):
    return [r for r in rows if r["server"] == server and (model is None or r["model"] == model)]


def _m(r, k, default=float("nan")):
    v = r["metrics"].get(k)
    return default if v is None else float(v)


def _rel(pred, real):
    return (pred - real) / real if real else float("nan")


# --------------------------------------------------------------------- sim
def _parse_bench(argv: list[str]):
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    parser = FlexibleArgumentParser(prog="vllm-sim")
    sub = parser.add_subparsers(dest="cmd")
    b = sub.add_parser("bench")
    cli._add_common_args(b)
    return parser.parse_args(["bench", *argv])


def _sim_worker(engine):
    o = engine
    for a in ("engine_core", "engine_core", "model_executor", "driver_worker", "worker"):
        o = getattr(o, a)
    return o


class SimHarness:
    """One in-process simulated engine per model; calibration values are swapped
    between runs (the KV-cache size is fixed when the engine is built)."""

    def __init__(self, model: str, device: str, runs_dir: Path, async_scheduling: bool = True):
        self.model, self.device, self.runs_dir = model, device, runs_dir
        self.async_scheduling = async_scheduling
        self.engine = None

    def run(self, pattern: dict, seed: int, cal: dict) -> dict:
        from vllm_sim.calibrate_serving import probe_argv
        argv = ["--model", self.model, "--device", self.device,
                "--runs-dir", str(self.runs_dir), "--quiet", *probe_argv(pattern, seed)]
        if self.async_scheduling:
            argv.append("--async-scheduling")
        for k in (*GPU_KEYS, *HOST_KEYS):
            argv += [f"--{k.replace('_', '-')}", str(cal[k])]
        args = _parse_bench(argv)
        settings = cli._settings(args)
        if self.engine is None:
            self.engine = driver.build_engine(cli._engine_options(args), settings)
        else:
            self.engine.vllm_config.additional_config["predsim"] = settings.to_dict()
            _sim_worker(self.engine).apply_settings(settings)
        result, _ = cli.run_one(args, engine=self.engine)
        Path(result["_path"]).unlink(missing_ok=True)  # fit runs are not kept
        return result["metrics"]

    def spec(self):
        return _sim_worker(self.engine).spec

    def chunk(self) -> int:
        return self.engine.vllm_config.scheduler_config.max_num_batched_tokens


def step_ms(spec, device: str, chunk: int, cu: float, mbu: float, abu: float,
            workload: list[tuple[int, int]], _cache={}) -> float:
    key = (id(spec), device, chunk, round(cu, 4), round(mbu, 4), round(abu, 4))
    cm = _cache.get(key)
    if cm is None:
        st = SimSettings(device=device, compute_util=cu, mem_bw_util=mbu)
        cm = CostModel(spec, st.topology(), chunk_size=chunk)
        if abu > 0:
            cm.attn_bw_scale = abu / mbu
        _cache[key] = cm
    return cm.step(workload).seconds * 1e3


def _linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return b, my - b * mx


def _nnls2(x1, x2, y, w):
    """min sum ((c1*x1 + c2*x2 - y) / w)^2 with c1, c2 >= 0 (2 unknowns)."""
    def solve(cols):
        X = [[(x1[i], x2[i])[c] / w[i] for c in cols] for i in range(len(y))]
        Y = [y[i] / w[i] for i in range(len(y))]
        out = [0.0, 0.0]
        if len(cols) == 1:
            sxx = sum(r[0] ** 2 for r in X)
            out[cols[0]] = sum(r[0] * t for r, t in zip(X, Y)) / sxx if sxx else 0.0
            return out
        a = sum(r[0] ** 2 for r in X)
        b = sum(r[0] * r[1] for r in X)
        d = sum(r[1] ** 2 for r in X)
        e = sum(r[0] * t for r, t in zip(X, Y))
        f = sum(r[1] * t for r, t in zip(X, Y))
        det = a * d - b * b
        if abs(det) < 1e-12:
            return [float("-inf"), 0.0]
        return [(d * e - b * f) / det, (a * f - b * e) / det]

    def cost(c):
        return sum(((c[0] * x1[i] + c[1] * x2[i] - y[i]) / w[i]) ** 2 for i in range(len(y)))

    cands = [c for c in (solve([0, 1]), solve([0]), solve([1]), [0.0, 0.0])
             if c[0] >= 0 and c[1] >= 0]
    return min(cands, key=cost)


def _sim_loss(harness, probes, cal, metric_weights):
    loss = 0.0
    for r in probes:
        m = harness[r["model"]].run(r["pattern"], r["seed"], cal)
        for k, w in metric_weights.items():
            loss += w * _rel(float(m.get(k) or 0.0), _m(r, k)) ** 2
    return loss


# --------------------------------------------------------------------- host stages
def fit_frontend(serial: list[dict]) -> dict:
    """Client latency outside the engine, fe(L) = a + b * L (ms, us/token), and
    the part on the way back (client TTFT - server TTFT: SSE, HTTP, client)."""
    xs = [r["pattern"]["input"] for r in serial]
    fe = [_m(r, "mean_ttft_ms") - _m(r, "server_mean_queue_ms", 0) - _m(r, "server_mean_prefill_ms")
          for r in serial]
    back = [_m(r, "mean_ttft_ms") - _m(r, "server_mean_ttft_ms") for r in serial]
    b, a = _linfit(xs, fe)
    _, out = _linfit(xs, back)
    return {"a_ms": a, "b_us_per_token": b * 1e3, "out_ms": min(max(0.0, out), max(a, 0.0)),
            "points": [{"probe": r["probe"], "model": r["model"], "input": x, "fe_ms": y,
                        "fit_ms": a + b * x} for r, x, y in zip(serial, xs, fe)]}


def _host_from(fe, fs_ms, fst_us, fot_us):
    return {
        "frontend_in_ms": round(max(0.0, fe["a_ms"] - fe["out_ms"] - fs_ms), 3),
        "frontend_in_us_per_token": round(max(0.0, fe["b_us_per_token"] - fst_us), 3),
        "frontend_out_ms": round(fe["out_ms"], 3),
        "frontend_service_ms": fs_ms, "frontend_service_us_per_token": fst_us,
        "frontend_us_per_output_token": fot_us,
    }


FS_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
FST_GRID = [0.0, 2.0, 5.0, 10.0, 20.0]
FOT_GRID = [0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 120.0, 160.0, 200.0, 250.0, 300.0, 400.0]


def fit_host(harness, rows, gpu_cal: dict, log=print) -> tuple[dict, dict]:
    """Stages 1, 4, 5: the host (API-server) terms, with the GPU side fixed."""
    serial = [r for r in rows if r["probe"].startswith("serial_")]
    bursts = [r for r in rows if r["probe"].startswith("burst_")]
    # streaming load at every concurrency probed: the largest batch is where a
    # too-high per-token cost saturates the API server
    streams = [r for r in rows if r["probe"].startswith("load_")
               or r["probe"] in ("decode_c8", "decode_c32", "decode_c96")]
    fe = fit_frontend(serial)
    log(f"[host] frontend outside the engine: {fe['a_ms']:.2f} ms + "
        f"{fe['b_us_per_token']:.2f} us/prompt token (way back {fe['out_ms']:.2f} ms)")
    best = None
    for fs, fst in itertools.product(FS_GRID, FST_GRID):
        if fs > fe["a_ms"] - fe["out_ms"] or fst > max(fe["b_us_per_token"], 0.0):
            continue
        loss = _sim_loss(harness, bursts, {**gpu_cal, **_host_from(fe, fs, fst, 0.0)},
                         {"mean_ttft_ms": 1.0, "mean_e2el_ms": 1.0})
        if best is None or loss < best[0]:
            best = (loss, fs, fst)
    _, fs, fst = best
    log(f"[host] API server per request: {fs} ms + {fst} us/prompt token")
    best = None
    for fot in FOT_GRID:
        # TPOT too: a per-token cost that saturates the API server slows token
        # delivery, which the measurements rule out.
        loss = _sim_loss(harness, streams, {**gpu_cal, **_host_from(fe, fs, fst, fot)},
                         {"mean_ttft_ms": 1.0, "mean_tpot_ms": 2.0})
        if best is None or loss < best[0]:
            best = (loss, fot)
    fot = best[1]
    log(f"[host] API server per streamed token: {fot} us")
    for name, v, grid in (("per-request", fs, FS_GRID), ("per-prompt-token", fst, FST_GRID),
                          ("per-output-token", fot, FOT_GRID)):
        if v == grid[-1]:
            log(f"[host] warning: the {name} API-server cost is at the top of its search range")
    host = _host_from(fe, fs, fst, fot)
    return host, {"frontend": fe, "service": {k: host[k] for k in (
        "frontend_service_ms", "frontend_service_us_per_token", "frontend_us_per_output_token")}}


# --------------------------------------------------------------------- GPU stages
def _decode_points(rows, specs, chunks):
    pts = []
    for r in rows:
        p = r["pattern"]
        if not r["probe"].startswith("decode_"):
            continue
        pts.append({"probe": r["probe"], "model": r["model"], "n": p["conc"],
                    "ctx": p["input"] + p["output"] // 2, "real": _m(r, "median_itl_ms"),
                    "spec": specs[r["model"]], "chunk": chunks[r["model"]]})
    return pts


def fit_decode(pts, device, cu):
    """Grid over memory / attention efficiency and the per-seq cap; least squares
    (non-negative) for step_overhead_ms + us_per_seq * min(n, cap)."""
    best = None
    mbus = [x / 100 for x in range(55, 101)]
    abus = [0.0] + [x / 100 for x in range(40, 101, 2)]
    caps = [0, 8, 16, 32, 64]
    for mbu, abu in itertools.product(mbus, abus):
        gpu = [step_ms(p["spec"], device, p["chunk"], cu, mbu, abu, [(p["ctx"], 1)] * p["n"])
               for p in pts]
        for cap in caps:
            seqs = [min(p["n"], cap) if cap else p["n"] for p in pts]
            so, sos = _nnls2([1.0] * len(pts), seqs, [p["real"] - g for p, g in zip(pts, gpu)],
                             [p["real"] for p in pts])
            pred = [g + so + sos * s for g, s in zip(gpu, seqs)]
            loss = sum(_rel(q, p["real"]) ** 2 for q, p in zip(pred, pts))
            if best is None or loss < best[0]:
                best = (loss, mbu, abu, cap, so, sos, pred, gpu)
    loss, mbu, abu, cap, so, sos, pred, gpu = best
    return {"mem_bw_util": mbu, "attn_bw_util": abu, "step_overhead_max_seqs": cap,
            "step_overhead_ms": so, "step_overhead_us_per_seq": sos * 1e3,
            "rms_rel_err": math.sqrt(loss / len(pts)),
            "points": [{"probe": p["probe"], "model": p["model"], "n": p["n"], "real_ms": p["real"],
                        "gpu_ms": g, "overhead_ms": q - g, "pred_ms": q, "err": _rel(q, p["real"])}
                       for p, g, q in zip(pts, gpu, pred)]}


def fit_prefill(serial, specs, chunks, device, dec: dict, fe: dict):
    """compute_util and the idle wake-up floor from server-side prefill times."""
    best = None
    for cu in [x / 100 for x in range(30, 101)]:
        raw = []
        for r in serial:
            L = r["pattern"]["input"]
            c = step_ms(specs[r["model"]], device, chunks[r["model"]], cu, dec["mem_bw_util"],
                        dec["attn_bw_util"], [(0, L)])
            c += dec["step_overhead_ms"] + dec["step_overhead_us_per_seq"] / 1e3
            # the engine was idle while the request went through the frontend
            raw.append((c, fe["a_ms"] + fe["b_us_per_token"] / 1e3 * L,
                        _m(r, "server_mean_prefill_ms")))
        for wf in [x / 2 for x in range(0, 121)]:
            pred = [max(c, min(c + gap, wf)) if wf else c for c, gap, _ in raw]
            loss = sum(_rel(q, real) ** 2 for q, (_, _, real) in zip(pred, raw))
            if best is None or loss < best[0]:
                best = (loss, cu, wf, pred, raw)
    loss, cu, wf, pred, raw = best
    return {"compute_util": cu, "idle_wakeup_floor_ms": wf,
            "rms_rel_err": math.sqrt(loss / len(raw)),
            "points": [{"probe": r["probe"], "model": r["model"], "real_ms": real, "pred_ms": q,
                        "err": _rel(q, real)} for r, q, (_, _, real) in zip(serial, pred, raw)]}


# --------------------------------------------------------------------- fits
METRICS = ("mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "median_itl_ms", "p99_itl_ms",
           "mean_e2el_ms")


def fit(out: Path, device: str, host_name: str, validate: list[str] | None = None) -> dict:
    """GPU profile + host profile from real-GPU probes (two model sizes or more)."""
    rows = load_probes(out)
    real = _by(rows, "real")
    if not real:
        raise SystemExit(f"no real-server probes in {out}/probes.jsonl")
    models = sorted({r["model"] for r in real})
    meta = real[0]
    harness = {m: SimHarness(m, device, out / "sim_runs") for m in models}
    zero = {**GPU_DEFAULT, **HOST_NONE}
    for m in models:  # build the engines (and get the model specs)
        harness[m].run(dict(input=32, output=2, prompts=1, conc=1), 0, zero)
    specs = {m: harness[m].spec() for m in models}
    chunks = {m: harness[m].chunk() for m in models}

    serial = [r for r in real if r["probe"].startswith("serial_")]
    fe = fit_frontend(serial)
    dpts = _decode_points(real, specs, chunks)
    cu = GPU_DEFAULT["compute_util"]
    for _ in range(2):  # decode and prefill depend on each other only weakly
        dec = fit_decode(dpts, device, cu)
        pre = fit_prefill(serial, specs, chunks, device, dec, fe)
        cu = pre["compute_util"]
    gpu = {"compute_util": cu, "mem_bw_util": dec["mem_bw_util"],
           "attn_bw_util": dec["attn_bw_util"], "idle_wakeup_floor_ms": pre["idle_wakeup_floor_ms"],
           "step_overhead_ms": round(dec["step_overhead_ms"], 3),
           "step_overhead_us_per_seq": round(dec["step_overhead_us_per_seq"], 2),
           "step_overhead_max_seqs": dec["step_overhead_max_seqs"]}
    print(f"[gpu] decode: memory {dec['mem_bw_util']:.2f}, attention {dec['attn_bw_util']:.2f}, "
          f"step overhead {dec['step_overhead_ms']:.3f} ms + {dec['step_overhead_us_per_seq']:.1f} "
          f"us/seq (cap {dec['step_overhead_max_seqs']}), rms err {dec['rms_rel_err']:.1%}")
    print(f"[gpu] prefill: compute {cu:.2f}, wake-up floor {pre['idle_wakeup_floor_ms']} ms, "
          f"rms err {pre['rms_rel_err']:.1%}")

    host, hrep = fit_host(harness, real, gpu)
    final = {**gpu, **host}
    table = [_row(r["probe"], r["model"], harness[r["model"]].run(r["pattern"], r["seed"], final),
                  r["metrics"]) for r in real]
    for path in validate or []:
        vr = json.loads(Path(path).read_text())
        pat = _pattern_of(vr)
        if pat is None or vr["config"]["model"] not in harness:
            print(f"skip validation run {path}: needs a random-dataset run of a probed model")
            continue
        m = harness[vr["config"]["model"]].run(pat, vr["config"]["seed"], final)
        table.append(_row(f"validate {Path(path).stem}", vr["config"]["model"], m, vr["metrics"]))
    shares = _iteration_shares(dec, _by(rows, "noop"))

    gpu_prof = {"device": device,
                "description": (f"{device} behind vLLM {meta['vllm']} (async scheduling), fitted on "
                                f"host {meta['host']} "
                                f"({', '.join(m.split('/')[-1] for m in models)}; calibrate_serving)."),
                "fitted": {"host": meta["host"], "cpu": meta["cpu"], "vllm": meta["vllm"],
                           "models": models, "created": meta["created"]},
                "values": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in gpu.items()}}
    host_prof = {"name": host_name, "cpu": meta["cpu"],
                 "description": (f"vLLM {meta['vllm']} API-server overheads on {meta['cpu']}, "
                                 f"fitted on host {meta['host']} with {device}."),
                 "fitted": {"host": meta["host"], "vllm": meta["vllm"], "gpu": device,
                            "governor": meta.get("governor"), "models": models,
                            "created": meta["created"]},
                 "values": host}
    report = {**hrep, "decode": _strip(dec), "prefill": _strip(pre), "gpu_profile": gpu_prof,
              "host_profile": host_prof, "iteration_shares": shares, "validation": table}
    (out / f"gpu-{device}.json").write_text(json.dumps(gpu_prof, indent=2) + "\n")
    (out / f"host-{host_name}.json").write_text(json.dumps(host_prof, indent=2) + "\n")
    (out / "fit_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    _print_shares(shares)
    _print_table(table)
    print(f"wrote {out}/gpu-{device}.json, {out}/host-{host_name}.json, {out}/fit_report.json")
    return report


def fit_auto(out: Path, device: str, log=print) -> dict:
    """This machine's host profile from `noop-spin` probes (no GPU), written to
    the profile cache as ``auto-<hostname>``."""
    rows = _by(load_probes(out), "noop-spin")
    if not rows:
        raise SystemExit(f"no noop-spin probes in {out}/probes.jsonl")
    meta = rows[0]
    # The no-op server prices steps with this device's GPU profile and has no
    # GPU worker overhead or wake-up; it runs without async scheduling.
    gpu = {**gpu_calibration(device), "idle_wakeup_floor_ms": 0.0, "step_overhead_ms": 0.0,
           "step_overhead_us_per_seq": 0.0, "step_overhead_max_seqs": 0}
    harness = {m: SimHarness(m, device, out / "sim_runs", async_scheduling=False)
               for m in {r["model"] for r in rows}}
    host, hrep = fit_host(harness, rows, gpu, log=log)
    final = {**gpu, **host}
    table = [_row(r["probe"], r["model"], harness[r["model"]].run(r["pattern"], r["seed"], final),
                  r["metrics"]) for r in rows]
    name = auto_name()
    prof = {"name": name, "cpu": meta["cpu"], "auto": True,
            "description": (f"Measured on this machine ({socket.gethostname()}) without a GPU: "
                            f"vLLM {meta['vllm']} API server on {meta['cpu']}."),
            "fitted": {"host": meta["host"], "vllm": meta["vllm"], "model": meta["model"],
                       "method": "noop-spin", "governor": meta.get("governor"),
                       "created": _dt.datetime.now().isoformat(timespec="seconds")},
            "values": host,
            "check": {r["probe"]: {k: r[k]["err"] for k in ("mean_ttft_ms", "mean_tpot_ms")}
                      for r in table}}
    dest = cache_dir() / "host" / f"{name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(prof, indent=2) + "\n")
    (out / "fit_report.json").write_text(json.dumps({**hrep, "profile": prof, "validation": table},
                                                    indent=2, default=str) + "\n")
    clear_cache()
    _print_table(table, log)
    log(f"wrote {dest}")
    return prof


# --------------------------------------------------------------------- reporting
def _strip(d):
    return {k: v for k, v in d.items() if k != "points"} | {
        "points": [{k: v for k, v in p.items() if k != "spec"} for p in d.get("points", [])]}


def _row(name, model, sim, real):
    return {"probe": name, "model": model.split("/")[-1],
            **{k: {"sim": sim.get(k), "real": real.get(k),
                   "err": _rel(float(sim.get(k) or 0.0), float(real.get(k) or 0.0))
                   if real.get(k) else None} for k in METRICS}}


def _pattern_of(run) -> dict | None:
    if run["config"].get("dataset_name") != "random" or not run["requests"]:
        return None
    ins = {q["prompt_len"] for q in run["requests"]}
    outs = {q["output_len"] for q in run["requests"]}
    if len(ins) != 1 or len(outs) != 1:
        return None
    p = dict(input=ins.pop(), output=outs.pop(), prompts=len(run["requests"]))
    if run["config"].get("max_concurrency"):
        p["conc"] = run["config"]["max_concurrency"]
    else:
        p["rate"] = run["config"].get("request_rate") or float("inf")
    return p


def _iteration_shares(dec, noop):
    """Per decode iteration: real time, GPU time (cost model), the GPU worker's
    per-step overhead, and the engine control plane alone (no-op server:
    engine-side decode time per token)."""
    cp = {r["probe"]: _m(r, "server_mean_decode_ms") / max(1, r["pattern"]["output"] - 1)
          for r in noop}
    out = []
    for p in dec["points"]:
        c = cp.get(p["probe"])
        out.append({"probe": p["probe"], "model": p["model"].split("/")[-1], "batch": p["n"],
                    "iteration_ms": p["real_ms"], "gpu_ms": p["gpu_ms"],
                    "step_overhead_ms": p["overhead_ms"],
                    "step_overhead_share": p["overhead_ms"] / p["real_ms"],
                    "control_plane_ms": c,
                    "control_plane_share": (c / p["real_ms"]) if c else None})
    return out


def _print_shares(shares, log=print):
    log("\nPer decode iteration (median ITL):")
    log(f"  {'probe':<16}{'model':<16}{'real':>7}{'GPU':>7}{'worker':>8}{'share':>7}"
        f"{'ctl-plane':>10}{'share':>7}")
    for s in shares:
        c = s["control_plane_ms"]
        log(f"  {s['probe']:<16}{s['model']:<16}{s['iteration_ms']:7.2f}{s['gpu_ms']:7.2f}"
            f"{s['step_overhead_ms']:8.2f}{s['step_overhead_share']:7.0%}"
            + (f"{c:10.2f}{s['control_plane_share']:7.1%}" if c else f"{'-':>10}{'-':>7}"))


def _print_table(table, log=print):
    log("\nSim vs measured (relative error):")
    log(f"  {'probe':<34}{'model':<16}" + "".join(f"{k[:-3]:>13}" for k in METRICS))
    for r in table:
        cells = [f"{'-' if r[k]['err'] is None else format(r[k]['err'], '+.1%'):>13}"
                 for k in METRICS]
        log(f"  {r['probe']:<34}{r['model']:<16}" + "".join(cells))
