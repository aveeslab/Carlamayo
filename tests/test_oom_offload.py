from types import SimpleNamespace

import pytest
import torch
from torch import nn

from module.adapters import SUPPORTED_VERSIONS, get_adapter
from module.oom_offload import drop_stale_prefetches, move_resident_tensors, resident_tensors


def _layer():
    # BatchNorm adds buffers, which must stream with their layer.
    return nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))


def _toy_alpamayo():
    """CPU module tree with the attribute layout of Alpamayo 2 Super."""
    model = nn.Module()
    model.vlm = nn.Module()
    model.vlm.model = nn.Module()
    lm = model.vlm.model.language_model = nn.Module()
    lm.embed_tokens = nn.Embedding(10, 4)
    lm.layers = nn.ModuleList(_layer() for _ in range(3))
    lm.norm = nn.LayerNorm(4)
    lm.rotary_emb = nn.Module()
    lm.rotary_emb.register_buffer("inv_freq", torch.ones(2), persistent=False)
    visual = model.vlm.model.visual = nn.Module()
    visual.patch_embed = nn.Linear(4, 4)
    visual.blocks = nn.ModuleList(_layer() for _ in range(2))
    model.vlm.lm_head = nn.Linear(4, 10, bias=False)
    model.vlm.lm_head.weight = lm.embed_tokens.weight  # tied weights
    model.expert = nn.Module()
    model.expert.expert = nn.Module()
    model.expert.expert.layers = nn.ModuleList(_layer() for _ in range(3))
    model.expert.expert.norm = nn.LayerNorm(4)
    model.expert.action_in_proj = nn.Linear(4, 4)
    model.expert.action_out_proj = nn.Linear(4, 4)
    return model


def _streamed(model):
    return [
        *model.vlm.model.language_model.layers,
        *model.vlm.model.visual.blocks,
        *model.expert.expert.layers,
    ]


def test_resident_tensors_are_everything_outside_the_streamed_layers():
    model = _toy_alpamayo()
    streamed = _streamed(model)
    streamed_ids = {id(t) for layer in streamed for t in (*layer.parameters(), *layer.buffers())}
    expected = [
        t for _, t in (*model.named_parameters(), *model.named_buffers())
        if id(t) not in streamed_ids
    ]

    resident = list(resident_tensors(model, streamed))

    assert {id(t) for t in resident} == {id(t) for t in expected}
    assert len(resident) == len(expected)  # the tied weight is yielded once
    lm = model.vlm.model.language_model
    assert any(t is lm.rotary_emb.inv_freq for t in resident)
    assert any(t is model.expert.action_out_proj.weight for t in resident)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_move_resident_tensors_keeps_streamed_layers_and_tied_weights():
    model = _toy_alpamayo()
    streamed = _streamed(model)

    move_resident_tensors(model, streamed, "cuda")

    for layer in streamed:
        assert all(t.device.type == "cpu" for t in (*layer.parameters(), *layer.buffers()))
    assert all(t.device.type == "cuda" for t in resident_tensors(model, streamed))
    # Parameters move in place, so the tied weights stay one Parameter.
    assert model.vlm.lm_head.weight is model.vlm.model.language_model.embed_tokens.weight


def test_every_version_primes_an_attached_pipeline():
    class Pipeline:
        def __init__(self):
            self.starts = 0

        def start_iteration(self):
            self.starts += 1

    model = SimpleNamespace(_oom_pipeline=Pipeline())
    for version in SUPPORTED_VERSIONS:
        get_adapter(version)._prime_oom_pipeline(model)
    assert model._oom_pipeline.starts == len(SUPPORTED_VERSIONS)
    get_adapter("1")._prime_oom_pipeline(SimpleNamespace())  # no pipeline attached


def test_a_pass_drops_the_other_modules_prefetches():
    vlm, vit, expert = (nn.ModuleList(nn.Linear(4, 4) for _ in range(2)) for _ in range(3))
    pipeline = SimpleNamespace(
        vlm_hook=SimpleNamespace(dma_done={0: "event"}),
        vis_hook=SimpleNamespace(dma_done={0: "event"}),
        exp_hook=SimpleNamespace(dma_done={1: "event"}),
    )
    drop_stale_prefetches(pipeline, vlm, vit, expert)
    x = torch.randn(1, 4)

    vit[1](x)  # only a stack's first layer starts a pass
    assert pipeline.vlm_hook.dma_done and pipeline.exp_hook.dma_done

    out = vit[0](x)  # e.g. 1.5 CFG: the ViT runs again after the VLM prefetched
    assert pipeline.vlm_hook.dma_done == {} and pipeline.exp_hook.dma_done == {}
    assert pipeline.vis_hook.dma_done == {0: "event"}
    torch.testing.assert_close(out, nn.functional.linear(x, vit[0].weight, vit[0].bias))
