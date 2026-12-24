# vLLM-Sim

Estimate how a vLLM deployment will handle a workload before you have the GPUs. Use vLLM-Sim to compare serving configurations, spot when latency starts to climb under load, and decide which setups to benchmark on real hardware.

vLLM-Sim is a plugin for stock **vLLM 0.33.0**. It runs vLLM's own scheduler and KV-cache manager, including chunked prefill, prefix caching and preemption. Instead of running model kernels, it estimates the cost of each step with an analytic roofline cost model of the chosen accelerator (NVIDIA A100, RTX A6000, H800, H20; Ascend 910B and 910C) and advances a virtual clock by that amount. As a result:

- No GPU and no model weights are needed. Simulation reads only the model's Hugging Face config and tokenizer.
- Time to first token (TTFT), time per output token (TPOT), inter-token latency (ITL), end-to-end latency, throughput and goodput are reported in **simulated time**. They are computed by `vllm bench serve`'s own metric code, so the numbers are directly comparable with a real benchmark.
- A run takes as long as the scheduler's CPU work, usually much less than the simulated duration.

![vLLM-Sim UI, Compare tab: a simulated run (blue) overlaid on a real vLLM run (orange) of the same workload, showing the TTFT distribution, output throughput, and running/waiting requests, KV-cache usage and generation throughput over time](docs/sim-vs-real-compare.png)

*The UI's Compare tab: a simulated run (blue) and a real `vllm serve` run (orange) of the same workload on 4 × A100 (TP=4) at 8 req/s. The simulated run used a GPU profile calibrated on that machine; with the uncalibrated defaults, results differ more.*

![The Compare tab's summary table for the same two runs: duration, throughput, TTFT, TPOT, ITL and end-to-end latency, peak running/waiting requests and peak KV-cache usage, with the simulated values within about 3% of the real ones](docs/table_compare_a100.png)

*The summary table for the same two runs. Percentages are the simulated run's difference from the real one.*

Some command, environment-variable and UI names still use the project's earlier name, **PredSim** (for example `PREDSIM_ENABLE` and the `predsim` vLLM platform plugin).

## Quick start

From the repository root, with Python 3.11 or newer (vLLM 0.33.0 does not install on 3.10):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The project pins vLLM to version `0.33.0`. This example simulates a synthetic workload on a modeled RTX A6000. It downloads the model config and tokenizer on first use if they are not cached.

```bash
vllm-sim bench \
  --model Qwen/Qwen2.5-1.5B-Instruct --device Nvidia_A6000 \
  --dataset-name random --random-input-len 256 --random-output-len 64 \
  --num-prompts 200 --request-rate 4 --seed 11
```

The command prints a result table, then a `RUN_ID <id>` line, and saves the run to `runs/<id>.json` under the current directory. Use `vllm-sim bench --help` for workload and engine options, `vllm-sim sweep --help` to vary one setting across runs, `vllm-sim workloads` to list the [common workloads](#workloads) such as ShareGPT, and `vllm-sim profiles` to list the calibration profiles that are installed.

No calibration profiles are bundled. Without one, the simulator uses generic efficiency defaults (60% of peak compute, 80% of peak memory bandwidth) and no serving overheads. For closer estimates, supply or measure a profile as described in [Calibration profiles](#calibration-profiles).

### Run the UI

To use the web UI instead of the command line, install the `ui` extra and start the app from the repository root:

```bash
python -m pip install -e '.[ui]'
python ui/app.py                  # then open http://localhost:5000
```

See [UI](#ui) for the port, remote access and other settings.

## Install

The simulator, the UI and the real vLLM server all run from one environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ui,test]'      # from the repository root
pytest                                     # optional: run the tests
```

The plugin is inactive unless `PREDSIM_ENABLE=1` is set (the simulator sets it itself), so a plain `vllm serve` from the same environment is ordinary vLLM.

Gated models (Llama 3, for example) need `huggingface-cli login`. When the root disk is small, put the caches elsewhere, for example `export HF_HOME=/data/$USER/hf_cache TMPDIR=/data/$USER/tmp`. When many simulations run in parallel, `export HF_HUB_OFFLINE=1` avoids Hugging Face rate limits once the model files are cached.

The end-to-end tests in `tests/test_engine.py` are skipped unless the config and tokenizer of `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (or `$PREDSIM_TEST_MODEL`) are in the Hugging Face cache.

## Interpreting results

- To compare a simulation with a real vLLM benchmark, match the model, workload, engine settings and hardware topology. Match cache state too when prefix caching is enabled.
- Accuracy depends on the GPU and host calibration. The built-in defaults are generic; calibrate against the target hardware before relying on absolute numbers. Simulated multi-node runs are projections, not measurements. Validate sizing decisions on the target system.
- Tensor and pipeline parallelism are modeled analytically. The simulator returns placeholder tokens, so it cannot evaluate model output quality. See [Limitations](#limitations).

## Command line: simulator

```bash
# One simulation: Llama-3-8B on 4 x H800 with TP=4, Poisson arrivals at 8 req/s
vllm-sim bench --model meta-llama/Meta-Llama-3-8B-Instruct \
    --device Nvidia_H800 --tp 4 \
    --dataset-name random --random-input-len 1024 --random-output-len 256 \
    --num-prompts 500 --request-rate 8 --goodput ttft:500 tpot:50

# Sweep one parameter (request_rate, tp, pp, device, max_num_seqs, ...)
vllm-sim sweep --model Qwen/Qwen2.5-7B-Instruct --device Nvidia_A100 \
    --dataset-name random --num-prompts 300 \
    --param request_rate --values 1,2,4,8,16
```

The dataset options are those of `vllm bench serve`: `random`, `sharegpt`, `hf`, `custom`, `prefix_repetition` and others. The arrival options are `--request-rate`, `--burstiness` and `--ramp-up-*`.

### Workloads

Common workloads have short names, so you do not need the `--dataset-*` options. Except for `random`, a workload is downloaded to this machine once and then read locally on every run (no network access per run):

```bash
vllm-sim workloads                         # list them, with download status
vllm-sim workloads download sharegpt       # download one or more
vllm-sim bench --model Qwen/Qwen2.5-1.5B-Instruct --device Nvidia_A6000 \
    --workload sharegpt --num-prompts 200 --request-rate 4
vllm-sim bench ... --workload gsm8k --download   # download first if missing
```

| name | dataset | download |
|---|---|---|
| `random` | synthetic prompts (`--random-input-len`, `--random-output-len`, ...) | none |
| `sharegpt` | ShareGPT V3 chat conversations (`anon8231489123/ShareGPT_Vicuna_unfiltered`) | about 670 MB |
| `instructcoder` | code-editing instructions (`likaixin/InstructCoder`) | about 150 MB |
| `mt-bench` | MT-Bench questions (`philschmid/mt-bench`) | under 1 MB |
| `humaneval` | HumanEval programming problems (`openai/openai_humaneval`) | under 1 MB |
| `gsm8k` | GSM8K math word problems (`openai/gsm8k`) | a few MB |
| `mlperf-llama2` | MLPerf inference prompts for Llama 2 (`mgoin/mlperf-inference-llama2-data`) | about 20 MB |

ShareGPT is saved under `~/.cache/vllm_sim/datasets/` (`PREDSIM_DATASET_DIR` to change it); the others go to the Hugging Face datasets cache (`HF_HOME`). Output lengths come from each dataset unless you pass `--sharegpt-output-len` or `--hf-output-len`. In the UI, pick the workload in the **Configure** tab; one that is not on this machine shows its download size and a **Download** button, and running it asks before downloading. The datasets are third-party data, downloaded by the user from Hugging Face and not distributed with vLLM-Sim; they come under their own terms, so check those before you redistribute prompts or results.

`vllm-sim bench --help` lists all options. Engine options have vLLM's names and defaults: `--max-num-seqs`, `--max-num-batched-tokens`, `--max-model-len`, `--gpu-memory-utilization`, `--no-prefix-caching`.

By default the simulator models only the GPU (`--host-profile none`) and schedules synchronously. To predict what a real `vllm serve` measures, add the host-CPU overheads and async scheduling (on by default in `vllm serve`):

```bash
vllm-sim bench --model Qwen/Qwen2.5-1.5B-Instruct --device Nvidia_A6000 \
    --host-profile auto --async-scheduling \
    --max-num-seqs 256 --max-num-batched-tokens 8192 --max-model-len 4096 \
    --gpu-memory-utilization 0.5 \
    --dataset-name random --random-input-len 256 --random-output-len 64 \
    --num-prompts 200 --request-rate 4 --seed 11 --goodput ttft:500 tpot:50
```

`--host-profile auto` measures this machine on first use (about 4 minutes, then cached). A named host profile (`--host-profile <name>`) skips the measurement.

The command prints `RUN_ID <id>`. Each run is saved as `runs/<id>.json` (`--runs-dir` to change it) and appears in the UI. The file holds:
- the bench metrics (the `vllm bench serve` keys: `mean_ttft_ms`, `p99_tpot_ms`, …);
- per-request records (queue, prefill and decode time, preemptions, cached tokens);
- time series of scheduler telemetry;
- the cost breakdown.

## Command line: real vLLM

To benchmark the same workload on a real GPU, start an ordinary `vllm serve` and run `vllm_sim.real`, which saves the result as a run file in the same format (marked `"source": "real"`, shown as REAL in the UI).

**1. Start the server** on a free GPU (check `nvidia-smi`). Use the same engine settings as the simulation. `VLLM_SERVER_DEV_MODE=1` allows emptying the prefix cache before each run.

```bash
VLLM_SERVER_DEV_MODE=1 CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --port 8000 --max-num-seqs 256 --max-num-batched-tokens 8192 \
    --max-model-len 4096 --gpu-memory-utilization 0.5
```

Wait until `curl -s localhost:8000/health` succeeds. For TP or PP, list that many GPUs in `CUDA_VISIBLE_DEVICES` and add `--tensor-parallel-size` / `--pipeline-parallel-size`.

**2. Benchmark it** with the same workload options as the simulation:

```bash
python -m vllm_sim.real --base-url http://localhost:8000 \
    --model Qwen/Qwen2.5-1.5B-Instruct --device-name "RTX A6000" \
    --reset-prefix-cache \
    --dataset-name random --random-input-len 256 --random-output-len 64 \
    --num-prompts 200 --request-rate 4 --seed 11 --goodput ttft:500 tpot:50
```

`--base-url`, `--model`, `--device-name` (label in the UI), `--tp`, `--pp`, `--label`, `--runs-dir` and `--reset-prefix-cache` are its own options; everything else goes to `vllm bench serve` unchanged. It also polls the server's `/metrics` every 0.25 s for the over-time charts and stores the server's own latency histograms. It prints `RUN_ID <id>`.

**3. Stop the server** with Ctrl+C, or `kill <pid>` of the `vllm serve` process. On a shared machine, do not use `pkill -f vllm`: it also stops other users' servers.

Use a new `--seed` for every run on the same server unless the prefix cache is reset. The random and ShareGPT datasets build the same prompts from the same seed, so a repeated seed hits the prefix cache and the run is faster than it should be. The run file's `summary.prefix_cache_hit_rate` shows it.

## Command line: comparing

Compare a simulated and a real run that used the same workload:

```bash
python -m vllm_sim.compare --sim-run <sim id> --real-run <real id>
```

It prints each metric (throughput, TTFT, TPOT, ITL, E2EL means and percentiles, engine queue+prefill, peak running/waiting requests, KV usage, preemptions) for both runs and the difference in %. A positive value means the simulator predicts more than the real server. `--json-out file.json` also writes the table as JSON.

`compare` can also start both runs itself against a server that is already up:

```bash
python -m vllm_sim.compare --model Qwen/Qwen2.5-1.5B-Instruct \
    --base-url http://localhost:8000 --device Nvidia_A6000 --device-name "RTX A6000" \
    --max-num-seqs 256 --max-num-batched-tokens 8192 --max-model-len 4096 \
    --gpu-memory-utilization 0.5 --async-scheduling \
    --dataset-name random --random-input-len 256 --random-output-len 64 \
    --num-prompts 200 --request-rate 4 --seed 12
```

The engine options and `--async-scheduling` go to the simulator only (the server already has its settings); the workload options go to both. This mode has no `--host-profile`, so the simulation has no host-CPU overheads unless you pass the `--frontend-*` and `--step-overhead-*` values. To use a host profile, run the two sides separately as above and compare the run ids.

## UI

The UI runs from a repository checkout (it is not part of the installed package) and needs the `ui` extra:

```bash
source .venv/bin/activate
python ui/app.py                  # from the repository root; http://localhost:5000
PORT=5055 python ui/app.py        # on another port
```

The UI listens on `127.0.0.1` only. It has no authentication and can start `vllm serve` on this machine's GPUs, so to use it from another machine, prefer an SSH tunnel: `ssh -L 5000:localhost:5000 <host>`, then open http://localhost:5000. `HOST=0.0.0.0` makes it listen on all interfaces; use that only on a trusted network. The page loads Chart.js and the Socket.IO client from the jsDelivr CDN, so the browser needs internet access.

Environment variables:

| variable | default | meaning |
|---|---|---|
| `PORT` | `5000` | UI port |
| `HOST` | `127.0.0.1` | UI listen address |
| `PREDSIM_RUNS_DIR` | `runs/` in the repository | where run files are saved and loaded |
| `PREDSIM_LOG_DIR` | `$TMPDIR` | parent of `predsim_ui/`, where the vLLM server logs go |
| `PREDSIM_SERVER_IDLE_MIN` | `10` | stop the UI's vLLM server after this many minutes unused (`0`: never) |

### Running

The **Configure** tab has one set of parameters for both sides: model, hardware (device, nodes, devices per node, TP, PP), engine settings (max sequences, batched tokens, model length, GPU memory utilization, prefix caching, async scheduling) and workload (one of the [common workloads](#workloads), prompts, lengths, rate, burstiness, seed, SLOs). Three buttons use these parameters:

- **Run simulation:** runs the simulator. No GPU is needed.
- **Run real vLLM:** starts `vllm serve` on local GPUs with the same settings and benchmarks it with `vllm bench serve`.
- **Run both & compare:** runs both and opens the comparison.

**Run real vLLM** and **Run both & compare** are enabled only if the selected device exists on this machine and the topology fits it (one node, TP × PP no larger than the local GPU count). The UI picks the GPUs with the least memory in use; you can choose others. Before it starts the server, it checks that every chosen GPU has `gpu_memory_utilization × total memory` free, and otherwise names the GPUs that are short.

The vLLM server is started with `VLLM_SERVER_DEV_MODE=1`, so the prefix cache can be emptied before every real run. Its log is in `$TMPDIR/predsim_ui/vllm_serve_<port>.log` (ports from 8100). **The server stays up after the run**, so the next run with the same settings starts at once. While it is up, it holds its GPU memory even when idle. It is stopped:
- after 10 minutes without a run using it (the Configure tab shows the time left; `PREDSIM_SERVER_IDLE_MIN` changes the limit, `0` turns it off);
- when you press **Stop vLLM server**;
- when a run needs different settings (the old server stops before the new one starts);
- when the UI exits.

The simulator's calibration (efficiencies and serving overheads) is not a run parameter. It comes from the device's GPU profile and the host profile, as described in [Calibration profiles](#calibration-profiles). The Configure tab shows the values in a collapsed section where they can be edited.

### Tabs

- **Configure:** the parameters and the buttons above. The **Serving frontend (host CPU)** profile defaults to *Auto: this machine*, which is measured on the first run and can be measured again with **Re-measure**.
- **Results:** KPIs, latency percentiles, CDFs and histograms.
- **Telemetry:** running and waiting requests, KV usage, prefill/decode tokens, throughput, device busy time and preemptions over time. Real runs show the charts that the server's `/metrics` provides.
- **Cost breakdown:** time per component (attention, FFN/MoE, norms, LM head, TP/PP communication); the compute- vs memory-bound split; a timeline of individual requests. Simulated runs only.
- **Compare:** overlay saved runs. Runs are marked SIM or REAL, and after **Run both** the simulated run shows its difference from the real one in %.
- **Sweep:** throughput and latency curves across a swept parameter.

## Simulator options

### Simulated hardware

| flag | meaning |
|---|---|
| `--device` | device type (see `vllm_sim/hw_config.py`) |
| `--number-of-ranks`, `--npus-per-rank` | nodes and devices per node |
| `--tp`, `--pp` | simulated tensor and pipeline parallelism (modeled analytically) |
| `--host-profile` | host CPU profile: vLLM's CPU-side serving overheads (default `none`) |
| `--compute-util`, `--mem-bw-util`, `--attn-bw-util` | achievable fraction of peak FLOPs / bandwidth (default: the device's GPU profile, else 0.6 / 0.8) |
| `--gpu-memory-utilization`, `--kv-cache-memory-bytes` | KV-cache budget, as in vLLM |

### Calibration profiles

The simulator's calibration has two independent parts, so any simulated device can be combined with any host CPU. **No profiles are bundled with vLLM-Sim**: measure your own as described below, or point `PREDSIM_PROFILES` at profiles you already have.

- **GPU profile** (`gpu/<device>.json`), picked by `--device`. It models model execution:
  - roofline efficiency (`compute_util`, `mem_bw_util`, `attn_bw_util`);
  - the GPU worker's per-step cost that async scheduling does not hide (`step_overhead_*`: input preparation, sampling, kernel launches);
  - the slow first step after the GPU was idle (`idle_wakeup_floor_ms`);
  - optionally, measured collective and PP-transfer times inside one node (`comm`), used instead of the analytic link model.

  Measuring these needs the GPU.
- **Host profile** (`host/<name>.json`), picked by `--host-profile`. It models vLLM's API server on the host CPU (`frontend_*`): HTTP, tokenization, detokenization and streaming, both as fixed latency and as a FIFO queue that bursts and streaming load wait in. The built-in `none` profile has no overheads.

Profiles are read from `~/.cache/vllm_sim/profiles/` (or `$PREDSIM_PROFILE_CACHE`) and from every directory in `PREDSIM_PROFILES=dir1:dir2`, each with `gpu/` and `host/` subdirectories; later directories override earlier ones. A minimal GPU profile looks like this (values are illustrative):

```json
{
  "device": "Nvidia_A6000",
  "description": "my calibration",
  "values": {"compute_util": 0.65, "mem_bw_util": 0.85, "attn_bw_util": 0.7}
}
```

Keys that a profile omits keep their defaults. `vllm-sim profiles` lists the profiles found and the one that matches this machine. Any `--frontend-*`, `--step-overhead-*` or `--*-util` flag overrides one value of a profile.

`--host-profile auto` (the UI default) uses **this machine's** host profile. The first run measures it without a GPU, which takes about 4 minutes. The result is cached in `~/.cache/vllm_sim/profiles/host/auto-<hostname>.json` and is measured again when the CPU or the vLLM version changes. To measure it on purpose:

```bash
python -m vllm_sim.calibrate_serving auto --model Qwen/Qwen2.5-7B [--force]
```

The measurement starts `vllm serve` with the vLLM-Sim worker as a no-op executor that busy-waits each step's priced time. The API server, tokenizer, scheduler and output path are vLLM's real ones, and requests and tokens move at real-serving pace, but no model runs. It then fits the host terms by simulating the same probes. Busy-waiting matters: when the no-op steps return at once, the CPU idles and the frontend appears slower than when real serving keeps it busy.

#### Fitting a GPU profile

Fit both profiles against `vllm serve` on the GPU with `vllm_sim.calibrate_serving`. The `probe` command runs a fixed set of probes:
- one request at a time;
- closed-loop decode at batch 1–96;
- long context;
- bursts;
- open-loop load.

Run the probes on two model sizes. Weight streaming grows with the model and the per-step overhead does not, which is how the fit separates them:

```bash
P="python -m vllm_sim.calibrate_serving probe --out calib --device Nvidia_A100 --serve-args=--generation-config=vllm"
$P --server real --gpus 0 --model Qwen/Qwen3-4B-Base
$P --server real --gpus 0 --model Qwen/Qwen2.5-7B
$P --server noop --model Qwen/Qwen2.5-7B      # optional: engine control plane alone
python -m vllm_sim.calibrate_serving fit --out calib --device Nvidia_A100 \
    --host-name my-host --validate runs/<a real run>.json
mkdir -p ~/vllm_sim_profiles/gpu ~/vllm_sim_profiles/host
cp calib/gpu-Nvidia_A100.json ~/vllm_sim_profiles/gpu/
cp calib/host-my-host.json ~/vllm_sim_profiles/host/
export PREDSIM_PROFILES=~/vllm_sim_profiles
```

For each decode iteration, the fit report shows:
- the measured time;
- the GPU part;
- the GPU worker's step overhead and its share;
- the engine control plane alone, from the `noop` probes.

## How it works

| piece | file |
|---|---|
| Platform plugin, active only when `PREDSIM_ENABLE=1`. Sets the worker class, disables compilation and CUDA graphs. | `vllm_sim/platform.py`, `vllm_sim/__init__.py` |
| Worker. It never builds the model and reports an analytic KV spec and a memory budget from the simulated hardware. Each step it prices the batch, advances the clock and returns placeholder tokens. | `vllm_sim/worker.py` |
| Virtual clock, swapped in for the `time` module in the vLLM modules that record request timing. | `vllm_sim/clock.py` |
| Discrete-event driver: injects requests at their simulated arrival times. | `vllm_sim/driver.py`, `vllm_sim/arrivals.py` |
| Cost model: per-op roofline, GQA, MoE, MLA, TP all-reduce, PP transfers. | `vllm_sim/cost_model.py`, `vllm_sim/model_spec.py` |
| Metrics and telemetry | `vllm_sim/metrics.py`, `vllm_sim/stat_logger.py`, `vllm_sim/recorder.py` |

### Limitations

- **PP:** stages are modeled without micro-batch overlap. Step time is the sum of the stage times plus the activation transfers.
- **Single process:** the simulator runs one real process, and TP/PP only enter the cost model and the KV budget.
- **Not modeled:** speculative decoding, LoRA, multimodal encoders and logprobs.
- **Output:** tokens are placeholders, so output quality cannot be evaluated.

## Paper and credits

If you use vLLM-Sim in research, cite *vLLM-Sim: Sizing LLM Serving Deployments Without the Hardware*, by Joseph Kampeas, Batya Kroizer, Chaya Levi, and Dror Mizrachi (Huawei Distributed and Parallel Software Lab). Presented as a poster at ISCOL 2026.

## License

Copyright (c) 2025 The vLLM-Sim authors.

vLLM-Sim is licensed under the GNU General Public License, version 3 only (`GPL-3.0-only`). See [LICENSE](LICENSE) for the license terms. Retain the applicable copyright and third-party notices.

vLLM-Sim imports vLLM and its other dependencies, which are installed separately from PyPI under their own licenses; it does not redistribute them.
