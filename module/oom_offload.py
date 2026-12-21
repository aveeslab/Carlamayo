# SPDX-FileCopyrightText: Copyright (c) 2026 AVEES Lab
# SPDX-License-Identifier: Apache-2.0
#
# Optional OOM-free Alpamayo loading via CPU-GPU layer streaming.

"""OOM-free Alpamayo loading via CPU<->GPU demand layering.

This is the integration glue between Carlamayo and ``oom-free-alpamayo``
(``third_party/oom-free-alpamayo``). With ``--oom-free``, Alpamayo's VLM / ViT /
Expert transformer layers are kept in pinned host memory and streamed to the GPU
on demand (``alpamayo_memopt``'s ``TriHookPipeline``), while every other module
and a planned subset of VLM layers stay on the GPU. This keeps Alpamayo's peak
VRAM low enough to run **alongside a live CARLA server** without quantization or
accuracy loss.

Every Alpamayo version has the same three stacks and runs them in the order the
pipeline's shared GPU buffers require: ViT, then the VLM passes (prefill and each
decode step), then the Expert passes (diffusion steps). Each version adapter loads
its model on the CPU and hands its stacks to :func:`attach_demand_layering`.

The residency plan (how many VLM layers stay GPU-resident) is computed at load
time from the *currently free* VRAM, so it adapts automatically to however much
the running CARLA server is already using — no separate profiling step or
``config.json`` is required.

Design notes
------------
* The model stays the normal Alpamayo model with a streaming pipeline attached as
  ``model._oom_pipeline``. The version adapters call
  ``model._oom_pipeline.start_iteration()`` before every inference, so the rest of
  the open/closed-loop code paths are unchanged.
* Offloading streams full-precision (bf16) layers, so it is mutually exclusive
  with ``--quantization``.
"""

import sys
from functools import partial
from pathlib import Path

import torch

# Default activation/transient headroom (GB) reserved on top of essentials +
# resident layers + double-flat-buffer, to absorb the ViT/diffusion activation
# spikes. Higher = safer (more streaming, slightly slower).
DEFAULT_HEADROOM_GB = 3.0
DEFAULT_MARGIN = 2

_REPO_ROOT = Path(__file__).resolve().parents[1]
_OOM_FREE_PKG = _REPO_ROOT / "third_party" / "oom-free-alpamayo"


def _ensure_memopt_importable():
    """Make ``alpamayo_memopt`` importable even if it was not pip-installed."""
    try:
        import alpamayo_memopt  # noqa: F401
        return
    except ImportError:
        pass
    if _OOM_FREE_PKG.is_dir() and str(_OOM_FREE_PKG) not in sys.path:
        sys.path.insert(0, str(_OOM_FREE_PKG))
    import alpamayo_memopt  # noqa: F401  (raise a clear ImportError if still missing)


def _free_vram_gb(device) -> float:
    free_b, _total_b = torch.cuda.mem_get_info(device)
    return free_b / (1024 ** 3)


def plan_resident_layers(
    num_layers: int,
    layer_size_mb: float,
    free_after_essentials_gb: float,
    headroom_gb: float = DEFAULT_HEADROOM_GB,
    margin: int = DEFAULT_MARGIN,
):
    """Pick how many / which VLM layers stay GPU-resident given free VRAM.

    Returns ``(resident_indices, num_resident, max_possible)``. The double-flat
    buffer (~2 layers) and ``headroom_gb`` of activation space are subtracted
    from the free VRAM before filling the rest with resident layers.
    """
    from alpamayo_memopt.profiler import (
        apply_conservative_margin,
        interleaved_placement,
    )

    dfb_gb = 2.0 * layer_size_mb / 1024.0
    available_gb = free_after_essentials_gb - headroom_gb - dfb_gb
    if available_gb <= 0:
        max_possible = 0
    else:
        max_possible = int(available_gb * 1024.0 / layer_size_mb)
    max_possible = min(max_possible, num_layers)
    num_resident = apply_conservative_margin(max_possible, margin=margin, minimum=0)
    num_resident = min(num_resident, num_layers)
    resident = interleaved_placement(num_resident, num_layers) if num_resident > 0 else []
    return resident, len(resident), max_possible


def resident_tensors(model, streamed_layers):
    """Yield each parameter and buffer of ``model`` outside ``streamed_layers`` once."""
    streamed = {id(m) for layer in streamed_layers for m in layer.modules()}
    seen = set()
    for module in model.modules():
        if id(module) in streamed:
            continue
        for tensor in (*module.parameters(recurse=False), *module.buffers(recurse=False)):
            if id(tensor) not in seen:
                seen.add(id(tensor))
                yield tensor


def move_resident_tensors(model, streamed_layers, device) -> None:
    """Move every parameter and buffer outside ``streamed_layers`` to ``device``.

    The streamed layers stay on the CPU for ``TriHookPipeline`` to pin. Tensors
    move in place through ``.data``, which keeps parameter identity, so tied
    weights and existing references stay valid.
    """
    target = torch.device(device)
    for tensor in resident_tensors(model, streamed_layers):
        tensor.data = tensor.data.to(target)


def drop_stale_prefetches(pipeline, vlm_layers, vit_blocks, expert_layers) -> None:
    """Make each stack's first layer drop the other two hooks' pending prefetches.

    The VLM, ViT and Expert hooks share two GPU slots, so a prefetch is valid only
    until another module runs, but the pinned ``TriHookPipeline`` trusts it longer.
    Alpamayo 1.5's CFG sampler runs the ViT again after a VLM pass whose auto-restart
    prefetched the first VLM layers; the next VLM pass then read the weights the ViT
    left in the slots. Layers whose prefetch is dropped load synchronously.
    """
    hooks = (pipeline.vlm_hook, pipeline.vis_hook, pipeline.exp_hook)
    for own, layers in zip(hooks, (vlm_layers, vit_blocks, expert_layers)):
        others = [h for h in hooks if h is not own]
        layers[0].register_forward_pre_hook(partial(_clear_prefetches, others))


def _clear_prefetches(hooks, _module, _inputs):
    for hook in hooks:
        hook.dma_done.clear()


def attach_demand_layering(
    model,
    vlm_layers,
    vit_blocks,
    expert_layers,
    device: str = "cuda",
    headroom_gb: float = DEFAULT_HEADROOM_GB,
    margin: int = DEFAULT_MARGIN,
    resident_override: int | None = None,
    verbose: bool = True,
) -> None:
    """Stream a CPU-loaded Alpamayo model's VLM / ViT / Expert stacks from host RAM.

    Moves everything outside the three stacks to ``device``, keeps the VLM layers
    the residency plan picks there too, and attaches a ``TriHookPipeline`` that
    streams the rest as ``model._oom_pipeline``.
    """
    _ensure_memopt_importable()

    from alpamayo_memopt.models import TriHookPipeline
    from alpamayo_memopt.profiler import get_vlm_layer_size_mb, interleaved_placement

    if not torch.cuda.is_available():
        raise RuntimeError("OOM-free offloading requires a CUDA device.")

    vit_blocks, expert_layers = list(vit_blocks), list(expert_layers)
    streamed = [*vlm_layers, *vit_blocks, *expert_layers]
    # The pipeline's GPU slots are bf16; a tensor of another dtype would be cast silently.
    dtypes = {t.dtype for layer in streamed for t in (*layer.parameters(), *layer.buffers())}
    if dtypes != {torch.bfloat16}:
        raise RuntimeError(f"OOM-free streams bf16 layers only; found {sorted(map(str, dtypes))}.")

    if verbose:
        print("[oom-free] Moving always-resident modules to GPU...")
    move_resident_tensors(model, streamed, device)
    torch.cuda.synchronize(device)

    essentials_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    free_after_essentials_gb = _free_vram_gb(device)
    layer_size_mb = get_vlm_layer_size_mb(vlm_layers)
    num_layers = len(vlm_layers)

    if resident_override is not None:
        n = max(0, min(int(resident_override), num_layers))
        # interleaved_placement always streams the last layer; honor an exact count.
        resident = list(range(n)) if n == num_layers else interleaved_placement(n, num_layers)
        max_possible = n
    else:
        resident, _n, max_possible = plan_resident_layers(
            num_layers,
            layer_size_mb,
            free_after_essentials_gb,
            headroom_gb=headroom_gb,
            margin=margin,
        )

    if verbose:
        print(
            f"[oom-free] VLM layers: {num_layers} x {layer_size_mb:.0f} MB | "
            f"essentials {essentials_gb:.2f} GB | free {free_after_essentials_gb:.2f} GB"
        )
        print(
            f"[oom-free] Resident VLM layers: {len(resident)}/{num_layers} "
            f"(max fit {max_possible}, margin {margin}, headroom {headroom_gb:.1f} GB)"
        )
        print(f"[oom-free] Streaming {num_layers - len(resident)} VLM + all ViT + all Expert layers")

    for i in resident:
        vlm_layers[i].to(device)

    # The version adapters prime this (start_iteration) before each inference.
    model._oom_pipeline = TriHookPipeline(
        vlm_layers, vit_blocks, expert_layers, vlm_resident=resident, device=device
    )
    drop_stale_prefetches(model._oom_pipeline, vlm_layers, vit_blocks, expert_layers)

    torch.cuda.synchronize(device)
    if verbose:
        used_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(f"[oom-free] Alpamayo VRAM after setup: {used_gb:.2f} GB allocated")
