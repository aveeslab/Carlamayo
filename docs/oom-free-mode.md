# OOM-Free Mode (CPU↔GPU Demand Layering)

`--oom-free` runs any Alpamayo version (`--version 1`, `1.5`, `2` or `2-edge`)
with **CPU↔GPU demand layering** from
[`third_party/oom-free-alpamayo`](../third_party/oom-free-alpamayo) instead of
loading the whole model onto the GPU. Alpamayo's VLM / ViT / Expert transformer
layers are kept in pinned host memory and streamed to the GPU on demand, while
the always-resident modules and a planned subset of VLM layers stay on the GPU.

This keeps Alpamayo's **peak VRAM low enough to run alongside a live CARLA
server** on a 16 GB GPU — the case where plain `--quantization` still runs out
of memory because CARLA (~6 GB) and the 4-bit model (~8 GB) together exceed the
card. Unlike quantization, demand layering keeps the model in **full precision**
(no accuracy loss).

> `--oom-free` cannot be combined with `--quantization` (demand layering streams
> full-precision bf16 layers) or `--max-gpu-memory-gb` (the residency plan sizes
> itself to the free VRAM).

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

It also needs enough host RAM to hold the full bf16 weights, plus what CARLA uses,
and a CUDA GPU:

| `--version` | Host RAM for the weights |
|---|---|
| `1`, `1.5` | ≥ 22 GB |
| `2` | ≥ 68 GiB |
| `2-edge` | ≥ 6 GB |

No separate profiling step or `config.json` is required — the residency
plan is computed at load time (see below).

## Usage

Open-loop (no CARLA needed):

```bash
python carlamayo.py --loop open --version 1.5 --oom-free
python carlamayo.py --loop open --version 2 --oom-free
python carlamayo.py --loop open --version 2-edge --oom-free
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

1. loads the model onto CPU and moves everything outside the VLM / ViT / Expert
   layer stacks (embeddings, output head, projections, diffusion) to the GPU,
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
| `--oom-free-resident` | auto | Force an exact number of GPU-resident VLM layers (overrides the auto plan; `0` streams them all). |

## Performance note

Demand layering trades latency for VRAM: each autoregressive decode token streams
the offloaded VLM layers over PCIe, so inference is **several times slower** than
a fully-resident model — the more layers that must be streamed (i.e. the less
free VRAM), the slower it gets. PCIe link width matters a lot: a GPU in an x8
slot streams at half the bandwidth of x16. For closed-loop driving, `--async`
keeps the simulation ticking while inference runs in the background.

## Per-version notes

| `--version` | VLM layers (resident or streamed) | ViT blocks | Expert layers |
|---|---|---|---|
| `1`, `1.5` | 36 × 368 MiB | 27 | 36 |
| `2` | 64 × 930 MiB | 27 | 64 |
| `2-edge` | 28 × 96 MiB | 27 | 28 |

- `2-edge` normally runs NVIDIA's compiled, CUDA-graph acceleration. CUDA graphs
  replay the layers without the hooks that stream them, so `--oom-free` runs
  2-edge eagerly instead.
- With every VLM layer streamed, `2` takes 12–17 s per inference, so on a small
  card it suits open-loop or `--async` runs rather than real-time control.

## Measured

One RTX PRO 6000 Blackwell (96 GB, PCIe 5.0 x16), frames 30 / 180 / 330 of one
recording, `INFERENCE_SEED` before each inference. In every run below the CoT
and trajectory were identical to a normal load (max |Δxyz| = 0 m), including the
1.5 CFG navigation path and VQA. Peak is PyTorch's peak allocated memory. The
normal 2-edge load here is eager; its compiled mode runs 0.32–0.35 s per frame.

| `--version` | Load | Resident VLM layers | Peak VRAM | Inference (s) |
|---|---|---|---|---|
| `1` | normal | 36/36 | 21.5 GB | 2.65 / 1.17 / 1.07 |
| `1` | `--oom-free` | 34/36 | 16.5 GB | 2.93 / 1.82 / 1.64 |
| `1` | `--oom-free --oom-free-resident 0` | 0/36 | 4.3 GB | 6.39 / 4.38 / 3.63 |
| `1.5` | normal | 36/36 | 22.1 GB | 2.05 / 1.21 / 1.16 |
| `1.5` | `--oom-free` | 34/36 | 17.1 GB | 2.67 / 1.77 / 1.72 |
| `1.5` | `--oom-free --oom-free-resident 0` | 0/36 | 4.9 GB | 5.27 / 4.87 / 4.38 |
| `2` | normal | 64/64 | 68.9 GB | 11.01 / 3.26 / 3.01 |
| `2` | `--oom-free` | 62/64 | 63.7 GB | 10.51 / 3.61 / 3.39 |
| `2` | `--oom-free --oom-free-resident 0` | 0/64 | 7.4 GB | 16.64 / 16.28 / 11.81 |
| `2-edge` | normal (eager) | 28/28 | 6.1 GB | 7.69 / 1.15 / 0.94 |
| `2-edge` | `--oom-free` | 26/28 | 4.9 GB | 2.16 / 1.39 / 1.12 |
| `2-edge` | `--oom-free --oom-free-resident 0` | 0/28 | 2.5 GB | 2.82 / 1.96 / 1.57 |

The first frame includes warm-up. On this card the automatic plan keeps all but
two VLM layers resident; on a smaller card it streams more of them and the
latency moves toward the `--oom-free-resident 0` row.

## Next to CARLA

Closed loop (`--loop closed --oom-free`, sync, normal mode) next to a CARLA 0.9.16
Epic server with Town03, its NPCs and the cameras on the same GPU. A ballast tensor
held the rest of the 96 GB card, so it behaved like the smaller card below. CARLA
used about 7.3 GiB. Each run was stopped after 300 s (1500 s for `2`, whose load
takes longer) and none ran out of memory.

| `--version` | Card | Resident VLM layers | Peak GPU use (CARLA + Alpamayo) | Inference (median) |
|---|---|---|---|---|
| `1` | 24 GiB | 22/36 | 21.9 GiB | 2.42 s |
| `1` | 16 GiB | 1/36 | 14.0 GiB | 5.74 s |
| `1.5` | 24 GiB | 22/36 | 22.1 GiB | 2.51 s |
| `2` | 32 GiB | 15/64 | 30.6 GiB | 16.7 s |
| `2-edge` | 16 GiB | 26/28 | 12.6 GiB | 1.10 s |
