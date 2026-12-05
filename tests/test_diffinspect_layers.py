import math

import numpy as np
import pytest
import torch
from torch import nn

from diffinspect.fixtures import load_fixture
from diffinspect.layers import (
    COUNTSKETCH_WIDTH,
    DIRECTION_WIDTH,
    SAMPLE_LIMIT,
    LayerTrace,
    _has_batch_contract,
    countsketch_basis,
    directional_features,
    lift_direction,
)
from diffinspect.native import NativeBackend
from diffinspect.records import json_bytes
from tests.test_diffinspect_native import tiny_pipeline


@pytest.mark.parametrize("kind", ["unet", "pixart-alpha"])
def test_end_to_end_forward_census(kind):
    torch.set_num_threads(1)
    pipe = tiny_pipeline(kind)
    backend = NativeBackend(pipe, kind, {}, "cpu", torch.float32)
    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    native = backend.run("circle", 7, settings, {}, capture=False)
    run = backend.run("circle", 7, settings, {"all_layers": True}, capture=True)
    assert run["image"] is not None, run["events"]
    assert native["raw_image_hash"] == run["raw_image_hash"]
    expected = {
        f"{component}.{name}" if name else component
        for component, root in pipe.components.items()
        if isinstance(root, nn.Module)
        for name, _ in root.named_modules(remove_duplicate=False)
    }
    by_path = {r["path"]: r for r in run["layers"]}
    assert expected == by_path.keys()
    assert by_path["vae"]["status"] == "forward_not_observed"
    assert by_path["vae.decoder"]["forward_calls"] == 1
    assert by_path["text_encoder"]["forward_calls"] == 2
    denoiser = "unet" if kind == "unet" else "transformer"
    assert by_path[denoiser]["completed_calls"] == 2
    assert any(r["type"] == "ModuleList" and not r["forward_calls"] for r in by_path.values())
    for row in by_path.values():
        if row["alias_of"] is None:
            assert row["summary_calls"] == row["floating_output_calls"]
    assert any(
        r["noise_interval"] == "outside_denoising" and r["timesteps"] == []
        for r in run["regions"]
        if r["module"].startswith("vae.decoder.")
    )
    assert {t for r in run["regions"] for t in r["timesteps"]} == {1.0, 11.0}
    streams = {r["stream"] for r in run["regions"]}
    assert {"text_key", "text_value", "module_output"} <= streams
    assert any(r["sampled_calls"] > 0 for r in run["regions"])
    predictions = [r for r in run["regions"] if r["stream"] == "model_prediction"]
    assert predictions and all(len(r["cfg_delta"]) == pipe.vae.config.latent_channels for r in predictions)
    assert all(r["directional_layout"].startswith("channel_grid_v1/cfg_conditioned/") for r in predictions)
    assert all("cfg_delta" not in r for r in run["regions"] if r["module"].startswith(("vae.", "text_encoder.")))
    if kind == "unet":
        assert "skip_input.0" in streams
        assert any(r.get("cfg_delta") for r in run["regions"] if r["module"] == "unet.conv_in")
    else:
        assert "image_tokens" in streams
    assert json_bytes([run["regions"], run["layers"]])
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in backend.denoiser.modules()
    )


def test_pooled_direction_resolves_equal_scalar_statistics():
    assert DIRECTION_WIDTH == COUNTSKETCH_WIDTH == 64
    assert LayerTrace.scope["directional_width_limit"] == 64
    a = torch.tensor([1., -1., 0., 0.])
    b = torch.tensor([-1., 1., 0., 0.])
    assert a.mean() == b.mean() and a.square().mean() == b.square().mean()
    assert directional_features(a)["directional"] == a.tolist()
    assert directional_features(b)["directional"] == b.tolist()
    for tensor in (torch.ones(1, 4096, 7, 9).transpose(-2, -1), torch.tensor(float("nan"))):
        features = directional_features(tensor)
        assert features["directional"] is None or len(features["directional"]) <= DIRECTION_WIDTH
        assert "cfg_delta" not in features
        assert "cfg_delta_ratio" not in features
        assert json_bytes(features)


def test_cfg_scope_and_branch_order_for_batched_spatial_activations():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_in = nn.Identity()
            self.ambiguous = nn.Identity()

        def forward(self, x):
            self.ambiguous(x)
            return self.conv_in(x)

    net = Net()
    data = torch.tensor([[1., -1.], [-2., 3.]]).reshape(2, 2, 1, 1).expand(-1,-1,4,5)
    regions = []
    trace = LayerTrace({"unet": net}, "unet", {}, regions)
    with trace.capture():
        trace.set_step(5, 0.5, cfg_pair=True)
        net(data)
        trace.set_step(1, 0.1)  # Guidance is disabled on this test call.
        net(data[:1])
    high = {r["module"]:r for r in regions if r["noise_level"] == 0.5}
    for path in ("unet", "unet.conv_in"):
        assert high[path]["directional"] == [-2., 3.]
        assert high[path]["cfg_delta"] == [-3., 4.]
        assert high[path]["cfg_delta_ratio"] == pytest.approx(5.0 / (math.sqrt(2.0) + 1e-8), rel=1e-5)
        assert high[path]["mean"] == pytest.approx(0.5)
        assert high[path]["source_elements"] == data[1].numel()
    assert "cfg_delta" not in high["unet.ambiguous"]
    assert "cfg_delta_ratio" not in high["unet.ambiguous"]
    assert high["unet.ambiguous"]["source_elements"] == data.numel()
    assert all("cfg_delta" not in r and "cfg_delta_ratio" not in r for r in regions if r["noise_level"] == 0.1)


def test_shared_module_inplace_outputs_and_failed_forwards():
    class TwoUses(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Identity()
            self.second = self.first

        def forward(self, value):
            self.first(value)
            value.add_(2)
            self.second(value)
            raise RuntimeError("interrupted")

    pipe = TwoUses()
    regions = []
    trace = LayerTrace({"net": pipe}, "unet", {}, regions)
    with pytest.raises(RuntimeError, match="interrupted"), trace.capture():
        pipe(torch.ones(4))
    rows = {r["path"]: r for r in trace.rows}
    assert rows["net"]["status"] == "forward_incomplete"
    assert rows["net.first"]["completed_calls"] == 2
    assert rows["net.second"]["alias_of"] == "net.first"
    assert rows["net.second"]["forward_calls"] is None
    assert len(regions) == 1
    assert regions[0]["exact_calls"] == 2
    assert regions[0]["mean"] == 2 and regions[0]["rms"] == 2
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in pipe.modules())


def test_strided_outputs_and_filters():
    module = nn.Identity()
    regions = []
    trace = LayerTrace({"unet": module}, "unet", {"noise_min": 0.4, "noise_max": 0.8}, regions)
    with trace.capture():
        trace.set_step(5, 0.5)
        module(torch.full((2048, 3), 5.0).T)
        trace.set_step(1, 0.1)
        module(torch.full((2048, 3), -1.0).T)
    (row,) = regions
    assert row["mean"] == row["rms"] == 5
    assert row["sampled_calls"] == 1 and row["sampled_elements"] <= SAMPLE_LIMIT
    assert row["timesteps"] == [5] and trace.rows[0]["completed_calls"] == 2
    assert trace.rows[0]["summary_calls"] == 1


def test_fixture_coverage_matches_inventory_and_legacy_gate():
    backend = load_fixture("fixture:shapes")
    settings = {"steps": 3}
    normal = backend.run("Draw a cobalt bell icon.", 12, settings, {}, capture=True)
    scanned = backend.run(
        "Draw a cobalt bell icon.", 12, settings, {"all_layers": True}, capture=True
    )
    assert np.array_equal(normal["image"], scanned["image"])
    assert {r["path"] for r in scanned["layers"]} == {n for n, _ in backend.named_modules() if n}
    known = backend.metadata["planted_region"]

    def middle(rows):
        return next(
            r for r in rows if all(r[k] == known[k] for k in ("module", "stream", "noise_interval"))
        )

    assert middle(normal["regions"])["mean"] == middle(scanned["regions"])["mean"]


def _dense_countsketch_matrix(width: int, sketch_dim: int = COUNTSKETCH_WIDTH) -> torch.Tensor:
    buckets, signs, scale = countsketch_basis(width, sketch_dim)
    k = min(width, sketch_dim)
    q = torch.zeros((k, width), dtype=torch.float32)
    q[buckets, torch.arange(width)] = signs * scale[buckets]
    return q


def test_countsketch_isometry_and_lift_unit_norm():
    for width in (1, 4, 64, 65, 100, 128, 768, 4096):
        k = min(width, COUNTSKETCH_WIDTH)
        buckets, signs, scale = countsketch_basis(width)
        assert buckets.shape == (width,)
        assert signs.shape == (width,)
        assert scale.shape == (k,)
        counts = torch.bincount(buckets, minlength=k)
        assert int(counts.min().item()) >= 1
        assert torch.allclose(scale, counts.float().rsqrt(), atol=1e-6)

        q = _dense_countsketch_matrix(width)
        assert torch.allclose(q @ q.T, torch.eye(k), atol=1e-5, rtol=1e-5)
        if width <= COUNTSKETCH_WIDTH:
            assert torch.equal(q, torch.eye(width))

        # Determinism check
        b2, s2, sc2 = countsketch_basis(width)
        assert torch.equal(buckets, b2) and torch.equal(signs, s2) and torch.equal(scale, sc2)

        gen = torch.Generator().manual_seed(width + 13)
        u_hat = torch.randn(k, generator=gen, dtype=torch.float32)
        u_hat = u_hat / u_hat.norm()
        lifted = lift_direction(u_hat, width)
        assert lifted.shape == (width,)
        assert float(lifted.norm().item()) == pytest.approx(1.0, abs=1e-5)
        assert torch.allclose(q @ lifted, u_hat, atol=1e-5, rtol=1e-5)

    # Sparse signal hidden at channel index 763 (previously skipped by 64-channel stride)
    sparse = torch.zeros(1, 768, 4, 4)
    sparse[:, 763] = 5.0
    feats = directional_features(sparse)
    assert len(feats["directional"]) == COUNTSKETCH_WIDTH
    expected = _dense_countsketch_matrix(768) @ sparse[0, :, 0, 0]
    assert np.linalg.norm(feats["directional"]) > 0.0
    assert feats["directional"] == pytest.approx(expected.tolist(), abs=1e-5)

    with pytest.raises(ValueError):
        countsketch_basis(0)
    with pytest.raises(ValueError):
        countsketch_basis(True)
    with pytest.raises((TypeError, ValueError)):
        countsketch_basis(4.5)
    with pytest.raises((TypeError, ValueError)):
        lift_direction(torch.ones(4), 4.5)
    with pytest.raises(ValueError):
        lift_direction(torch.ones(10), 128)


def test_token_mask_isolates_content_from_padding_and_sequential_cfg_pairs():
    gen = torch.Generator().manual_seed(99)
    signal = torch.randn(128, generator=gen)
    delta_sig = torch.randn(128, generator=gen) * 0.5

    # Pad indices 0 and 4..15 carry huge distractor magnitudes; content is 1..3.
    uncond_t = torch.full((1, 16, 128), -150.0)
    uncond_t[:, 1:4, :] = signal
    cond_t = torch.full((1, 16, 128), 300.0)
    cond_t[:, 1:4, :] = signal + delta_sig

    mask = torch.zeros(16, dtype=torch.bool)
    mask[1:4] = True

    masked = directional_features(cond_t, token_mask=mask)
    clean = directional_features(cond_t[:, 1:4, :])
    assert masked["directional"] == pytest.approx(clean["directional"], abs=1e-5)
    assert "/token_masked" in masked["directional_layout"]

    # Varying content token counts with identical sequence tensor shape share layout
    mask_longer = torch.zeros(16, dtype=torch.bool)
    mask_longer[1:6] = True
    assert (
        directional_features(cond_t, token_mask=mask)["directional_layout"]
        == directional_features(cond_t, token_mask=mask_longer)["directional_layout"]
    )

    # Sequence of masks (as returned by extract_content_mask) resolves by exact or summed length
    list_masked = directional_features(cond_t, token_mask=[torch.zeros(7, dtype=torch.bool), mask])
    assert list_masked["directional"] == pytest.approx(clean["directional"], abs=1e-5)
    concat_masked = directional_features(cond_t, token_mask=[mask[:4], mask[4:]])
    assert concat_masked["directional"] == pytest.approx(clean["directional"], abs=1e-5)

    # All-False mask falls back safely without NaN
    empty_masked = directional_features(cond_t, token_mask=torch.zeros(16, dtype=torch.bool))
    assert all(math.isfinite(v) for v in empty_masked["directional"])

    # Explicit uncond_value computes exact cfg_delta & cfg_delta_ratio over masked tokens
    q128 = _dense_countsketch_matrix(128)
    expected_uncond = q128 @ signal
    expected_delta = q128 @ delta_sig
    expected_ratio = float(expected_delta.norm() / (expected_uncond.norm() + 1e-8))
    explicit = directional_features(cond_t, token_mask=mask, uncond_value=uncond_t)
    assert "/cfg_conditioned/" in explicit["directional_layout"]
    assert explicit["cfg_delta"] == pytest.approx(expected_delta.tolist(), abs=1e-5)
    assert explicit["cfg_delta_ratio"] == pytest.approx(expected_ratio, rel=1e-5, abs=1e-5)

    # Sequential CFG inside LayerTrace: DiT/FLUX prefixes, call-0/call-1 buffering, no branch mixing
    class DummyBlock(nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    class DummyDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList([DummyBlock()])
            self.single_transformer_blocks = nn.ModuleList([DummyBlock()])
            self.context_embedder = nn.Identity()
            self.caption_projection = DummyBlock()
            self.add_embedding = DummyBlock()
            self.attn1 = DummyBlock()
            self.attn2 = DummyBlock()
            self.attn = DummyBlock()
            self.ambiguous = nn.Identity()

        def forward(self, hidden_states):
            h = self.context_embedder(hidden_states)
            h = self.caption_projection(h)
            h = self.add_embedding(h)
            h = self.attn1(h)
            h = self.attn2(h)
            h = self.attn(h)
            h = self.transformer_blocks[0](h)
            h = self.single_transformer_blocks[0](h)
            self.ambiguous(h)
            return h

    dit = DummyDiT()
    regions = []
    trace = LayerTrace({"transformer": dit}, "transformer", {}, regions)
    seq_uncond = torch.full((1, 16, 128), -2.0)
    seq_cond = torch.full((1, 16, 128), 3.0)
    expected_cond_vec = (q128 @ torch.full((128,), 3.0)).tolist()
    expected_uncond_vec = q128 @ torch.full((128,), -2.0)
    expected_seq_delta = (q128 @ torch.full((128,), 5.0)).tolist()
    expected_seq_ratio = float(
        torch.tensor(expected_seq_delta).norm() / (expected_uncond_vec.norm() + 1e-8)
    )
    with trace.capture():
        trace.set_step(7, 0.5, sequential_cfg=True)
        dit(seq_uncond)
        dit(seq_cond)

    by_mod = {r["module"]: r for r in regions}
    contracted_paths = (
        "transformer",
        "transformer.transformer_blocks.0",
        "transformer.single_transformer_blocks.0",
        "transformer.context_embedder",
        "transformer.caption_projection",
        "transformer.add_embedding",
        "transformer.attn1",
        "transformer.attn2",
        "transformer.attn",
    )
    for path in contracted_paths:
        assert by_mod[path]["calls"] == 1
        assert by_mod[path]["mean"] == pytest.approx(3.0, abs=1e-5)
        assert by_mod[path]["source_elements"] == seq_cond.numel()
        assert by_mod[path]["directional"] == pytest.approx(expected_cond_vec, abs=1e-5)
        assert by_mod[path]["cfg_delta"] == pytest.approx(expected_seq_delta, abs=1e-5)
        assert by_mod[path]["cfg_delta_ratio"] == pytest.approx(expected_seq_ratio, rel=1e-5)
    assert "cfg_delta" not in by_mod["transformer.ambiguous"]
    assert "cfg_delta_ratio" not in by_mod["transformer.ambiguous"]
    assert by_mod["transformer.ambiguous"]["calls"] == 2

    # Explicit call_phase (including cond-first FLUX ordering) & LayerTrace.add(..., token_mask, uncond_value)
    regions_phase = []
    trace_phase = LayerTrace({"transformer": dit}, "transformer", {}, regions_phase)
    mask_exact = torch.zeros(16, dtype=torch.bool)
    mask_exact[1:3] = True
    with trace_phase.capture():
        trace_phase.set_step(7, 0.5, sequential_cfg=True, call_phase="cond")
        dit(seq_cond)
        trace_phase.set_step(7, 0.5, sequential_cfg=True, call_phase="uncond")
        dit(seq_uncond)
        trace_phase.set_step(3, 0.2)
        trace_phase.add(
            "transformer.context_embedder",
            "context_embedder",
            "text_conditioning.content",
            cond_t,
            conditioned=True,
            uncond_value=uncond_t,
            token_mask=mask,
        )
        trace_phase.add(
            "transformer.context_embedder",
            "context_embedder",
            "text_conditioning.exact",
            cond_t,
            conditioned=True,
            uncond_value=uncond_t,
            token_mask=mask_exact,
        )
    phase_by_key = {(r["module"], r["stream"], r["noise_interval"]): r for r in regions_phase}
    ctx_seq = phase_by_key[("transformer.context_embedder", "module_output", "middle [1/3,2/3)")]
    assert ctx_seq["mean"] == pytest.approx(3.0, abs=1e-5)
    assert ctx_seq["cfg_delta"] == pytest.approx(expected_seq_delta, abs=1e-5)
    assert ctx_seq["cfg_delta_ratio"] == pytest.approx(expected_seq_ratio, rel=1e-5)
    ctx_masked = phase_by_key[("transformer.context_embedder", "text_conditioning.content", "low [0,1/3)")]
    assert ctx_masked["source_elements"] == 3 * 128
    assert ctx_masked["mean"] == pytest.approx(float(cond_t[:, 1:4, ::2].mean()), abs=1e-5)
    assert ctx_masked["directional"] == pytest.approx(clean["directional"], abs=1e-5)
    assert ctx_masked["cfg_delta"] == pytest.approx(expected_delta.tolist(), abs=1e-5)
    assert ctx_masked["cfg_delta_ratio"] == pytest.approx(expected_ratio, rel=1e-5)
    ctx_exact = phase_by_key[("transformer.context_embedder", "text_conditioning.exact", "low [0,1/3)")]
    assert ctx_exact["exact_calls"] == 1
    assert ctx_exact["source_elements"] == 2 * 128
    assert ctx_exact["mean"] == pytest.approx(float((signal + delta_sig).mean()), abs=1e-5)


def test_dit_batch_contract_prefixes_and_embedding_rejection():
    class CustomAttn(nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    x2 = torch.zeros(2, 8, 16)
    x1 = torch.zeros(1, 8, 16)
    emb = nn.Embedding(8, 16)
    idx = torch.zeros(2, 8, dtype=torch.long)

    for path in (
        "transformer.transformer_blocks.0",
        "transformer.single_transformer_blocks.0",
        "transformer.context_embedder",
        "transformer.caption_projection",
        "transformer.add_embedding",
        "transformer.attn1",
        "transformer.attn2",
        "transformer.attn",
        "transformer.transformer_blocks.0.attn",
    ):
        assert _has_batch_contract(path, CustomAttn(), (x2,), {})
        assert not _has_batch_contract(path, CustomAttn(), (x1,), {})
        assert _has_batch_contract(path, CustomAttn(), (x1,), {}, batch_size=1)

    assert _has_batch_contract("transformer.caption_projection", CustomAttn(), (), {"caption": x2})
    assert not _has_batch_contract("transformer.transformer_blocks.0.pos_embed", emb, (idx,), {})
    assert not _has_batch_contract("transformer.attention_weights", CustomAttn(), (x2,), {})
    assert not _has_batch_contract("transformer.time_text_embed", CustomAttn(), (x2,), {})


def test_sequential_cfg_edge_cases_and_sd3_mask_concat():
    sd3_t = torch.full((1, 20, 128), 50.0)
    sd3_t[:, 1:3, :] = 1.0
    sd3_t[:, 9:11, :] = 1.0
    m1 = torch.zeros(8, dtype=torch.bool)
    m2 = torch.zeros(8, dtype=torch.bool)
    m3 = torch.zeros(12, dtype=torch.bool)
    m1[1:3] = True
    m2[1:3] = True
    m3[1:3] = True
    sd3_masked = directional_features(sd3_t, token_mask=[m1, m2, m3])
    clean = directional_features(torch.ones(1, 4, 128))
    assert sd3_masked["directional"] == pytest.approx(clean["directional"], abs=1e-5)

    mod = nn.Identity()
    regions = []
    trace = LayerTrace({"transformer": mod}, "transformer", {}, regions)
    with pytest.raises(ValueError, match="Unsupported call_phase"):
        trace.set_step(1, 0.5, sequential_cfg=True, call_phase="invalid")
    with trace.capture():
        trace.set_step(1, 0.5, sequential_cfg=True, call_phase="cond")
        mod(torch.ones(1, 4, 128))
    assert len(regions) == 1
    assert regions[0]["directional_layout"].startswith("channel_grid_v1/whole_output/")
    assert "cfg_delta" not in regions[0]
    assert "cfg_delta_ratio" not in regions[0]

    # Non-denoiser module with conditioned=True under sequential_cfg=True records immediately (never buffered),
    # while explicit uncond_value still works on non-denoiser modules.
    non_denoiser_regions = []
    text_enc = nn.Identity()
    denoiser = nn.Identity()
    trace_nd = LayerTrace({"text_encoder": text_enc, "transformer": denoiser}, "transformer", {}, non_denoiser_regions)
    with trace_nd.capture():
        trace_nd.set_step(5, 0.5, sequential_cfg=True, call_phase="uncond")
        assert trace_nd.add("text_encoder", "text_encoder", "text_conditioning", torch.ones(1, 4, 16), conditioned=True)
        assert trace_nd._seq_buffer == {}
        assert trace_nd.add(
            "text_encoder",
            "text_encoder",
            "text_conditioning.explicit",
            torch.full((1, 4, 16), 3.0),
            conditioned=True,
            uncond_value=torch.ones(1, 4, 16),
        )
    by_stream = {r["stream"]: r for r in non_denoiser_regions}
    assert by_stream["text_conditioning"]["noise_interval"] == "outside_denoising"
    assert "cfg_delta" not in by_stream["text_conditioning"]
    assert by_stream["text_conditioning.explicit"]["cfg_delta"] == pytest.approx([2.0] * 16)
    assert by_stream["text_conditioning.explicit"]["cfg_delta_ratio"] == pytest.approx(
        8.0 / (4.0 + 1e-8), rel=1e-5
    )

    # Orphaned uncond call is dropped cleanly without corrupting subsequent steps.
    orphan_regions = []
    trace_orphan = LayerTrace({"transformer": mod}, "transformer", {}, orphan_regions)
    q128 = _dense_countsketch_matrix(128)
    with trace_orphan.capture():
        trace_orphan.set_step(7, 0.5, sequential_cfg=True, call_phase="uncond")
        mod(torch.full((1, 4, 128), -99.0))
        trace_orphan.set_step(3, 0.2, sequential_cfg=True)
        mod(torch.full((1, 4, 128), -2.0))
        mod(torch.full((1, 4, 128), 3.0))
    assert len(orphan_regions) == 1
    assert orphan_regions[0]["noise_interval"] == "low [0,1/3)"
    assert orphan_regions[0]["calls"] == 1
    assert orphan_regions[0]["mean"] == pytest.approx(3.0, abs=1e-5)
    assert orphan_regions[0]["cfg_delta"] == pytest.approx((q128 @ torch.full((128,), 5.0)).tolist(), abs=1e-5)
