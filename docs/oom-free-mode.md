# OOM-Free Mode (CPU↔GPU Demand Layering)

`--oom-free` runs Alpamayo 1.5 (`--version 1.5`) or Alpamayo 2 Super
(`--version 2`) with **CPU↔GPU demand layering** from
[`third_party/oom-free-alpamayo`](../third_party/oom-free-alpamayo) instead of
loading the whole model onto the GPU. Alpamayo's VLM / ViT / Expert transformer
layers are kept in pinned host memory and streamed to the GPU on demand, while
the always-resident modules and a planned subset of VLM layers stay on the GPU.

This keeps Alpamayo's **peak VRAM low enough to run alongside a live CARLA
server** on a 16 GB GPU — the case where plain `--quantization` still runs out
of memory because CARLA (~6 GB) and the 4-bit model (~8 GB) together exceed the
card. Unlike quantization, demand layering keeps the model in **full precision**
(no accuracy loss).

> `--oom-free` and `--quantization` are mutually exclusive: demand layering
> streams full-precision (bf16) layers.

## Requirements

`third_party/oom-free-alpamayo` is a git submodule, fetched alongside the
Alpamayo submodule by:

```bash
git submodule update --init --recursive
```

The `alpamayo_memopt` package then needs to be importable. Installing it
editable into the inference environment is recommended (matches the Alpamayo
submodule pattern):

```bash
pip install --no-deps -e third_party/oom-free-alpamayo
```

This step is optional: `module/oom_offload.py` falls back to adding the
submodule directory to `sys.path`, so `--oom-free` also works with just the
submodule checked out.

It also needs enough host RAM to hold the full weights (**≥ 22 GB DRAM** for
Alpamayo 1.5, **≥ 68 GiB** for Alpamayo 2 Super, plus what CARLA uses) and a
CUDA GPU. No separate profiling step or `config.json` is required — the residency
plan is computed at load time (see below).

## Usage

Open-loop (no CARLA needed):

```bash
python carlamayo.py --loop open --version 1.5 --oom-free
python carlamayo.py --loop open --version 2 --oom-free
```

Closed-loop (keep CARLA running the whole time):

```bash
# CARLA stays up; only Alpamayo is offloaded.
python carlamayo.py --loop closed --version 1.5 --mode normal --oom-free
# Recommended for closed-loop: run inference off the tick loop.
python carlamayo.py --loop closed --version 1.5 --mode normal --oom-free --async
```

In closed-loop, the model is loaded **after** CARLA has spawned its map, NPCs and
cameras, so the residency plan is computed against the VRAM CARLA actually
leaves free.

## How residency is planned

At load time the loader:

1. loads the model onto CPU and moves the always-resident modules to the GPU,
2. measures the **currently free** VRAM (so it adapts to however much the running
   CARLA server is using),
3. fills the free VRAM (minus a `headroom` reserve for activation spikes and the
   double-flat-buffer) with GPU-resident VLM layers using interleaved placement,
4. streams every remaining VLM layer plus all ViT and Expert layers on demand
   via `alpamayo_memopt.TriHookPipeline`.

More resident layers → faster but more VRAM; fewer → slower but smaller peak.

## Tuning knobs

| Flag | Default | Meaning |
|---|---|---|
| `--oom-free-headroom-gb` | `3.0` | VRAM (GB) reserved for activation spikes. Lower → more resident layers (faster), higher → safer. |
| `--oom-free-margin` | `2` | Safety margin subtracted from the max resident VLM-layer count. |
| `--oom-free-resident` | auto | Force an exact number of GPU-resident VLM layers (overrides the auto plan). |

## Performance note

Demand layering trades latency for VRAM: each autoregressive decode token streams
the offloaded VLM layers over PCIe, so inference is **several times slower** than
a fully-resident model — the more layers that must be streamed (i.e. the less
free VRAM), the slower it gets. PCIe link width matters a lot: a GPU in an x8
slot streams at half the bandwidth of x16. For closed-loop driving, `--async`
keeps the simulation ticking while inference runs in the background.

## Alpamayo 2 Super

Alpamayo 2 Super has the same Qwen3-VL backbone as Alpamayo 1.5 and runs ViT,
VLM and Expert in the same order per inference, so it uses the same pipeline.
Only its expert layers sit one level deeper (`model.expert.expert.layers`).

Its size changes the trade-off. The streamed stacks are 64 VLM layers of
0.91 GiB each (58.1 GiB), 27 ViT blocks (0.77 GiB) and 64 Expert layers
(4.5 GiB). About 3.3 GiB of embeddings, output head and projections stay
resident. On a 32 GB GPU that also runs a CARLA server using 6 GB, the planner
keeps about 17 VLM layers resident, so each generated token streams about
43 GiB. Over PCIe 5.0 x16 (64 GB/s) that takes at least 0.7 s per token, and
one inference takes tens of seconds. These figures are estimates from the
checkpoint's tensor sizes and the planner above.

The synchronous closed loop calls the model at every 0.1 s tick, so each
simulated second costs ten inferences. `--async` does not help here: the ego
brakes once its trajectory is older than `TRAJECTORY_MAX_AGE_SEC` (3 s). Use
OOM-free mode for Alpamayo 2 in open loop or for short synchronous closed-loop
runs, and use 4-bit `--quantization` where full precision is not required.
