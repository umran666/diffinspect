import numpy as np
import pytest
import torch
from diffusers.models.attention_processor import (
    Attention,
    AttnProcessor,
    AttnProcessor2_0,
)

from diffinspect.layers import LayerTrace
from diffinspect.native import NativeBackend
from diffinspect.routing import _attention_mass, observe_routing
from tests.test_diffinspect_native import tiny_pipeline


@pytest.mark.parametrize("eager", [False, True])
def test_native_cross_attention_reports_actual_processor_visibility_and_preserves_parity(eager):
    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    processor = AttnProcessor() if eager else AttnProcessor2_0()
    pipe.unet.set_attn_processor(processor)
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    settings = {"steps": 1, "height": 8, "width": 8, "guidance_scale": 2.0}
    native = backend.run("circle", 17, settings, {}, capture=False)
    capture = backend.run("circle", 17, settings, {"all_layers": True}, capture=True)
    assert capture["image"] is not None, capture["events"]
    assert np.array_equal(native["image"], capture["image"])
    assert native["raw_image_hash"] == capture["raw_image_hash"]
    routing = capture["runtime"]["routing"]
    assert routing["router_status"] == "no_declared_router_found"
    assert routing["attention"]
    for row in routing["attention"]:
        assert row["path"].endswith(".attn2") and row["forward_calls"] == 1
        module = pipe.unet.get_submodule(row["path"].removeprefix("unet."))
        assert module.processor is processor and "get_attention_scores" not in vars(module)
        if eager:
            assert row["status"] == "observed" and row["score_returns"] == 1
            record = row["observations"][0]
            assert record["key_stream"] == "encoder_context_positions"
            assert record["timestep"] is not None and record["noise_level"] is not None
            assert record["key_positions"] == list(range(16))
            assert set(record["mean_key_mass"]) == {"conditioned", "unconditioned"}
            for vector in record["mean_key_mass"].values():
                assert sum(vector) == pytest.approx(1, abs=1e-5)
        else:
            assert row["status"] == "probabilities_unobservable"
            assert row["score_returns"] == 0 and row["observations"] == []


def test_key_mass_matches_returned_probabilities_and_keeps_subsampled_key_mass():
    probs = torch.tensor(
        [
            [[0.0, 1.0], [0.5, 0.5]],
            [[1.0, 0.0], [0.5, 0.5]],
            [[1.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ]
    )
    record = _attention_mass(probs, True, 2)
    assert record["mean_key_mass"] == {"unconditioned": [0.5, 0.5], "conditioned": [0.75, 0.25]}
    assert not record["sampled"]
    expanded = torch.full((35, 65, 129), 1.0 / 129)
    record = _attention_mass(expanded, False, 35)
    assert record["head_row_stride"] == 3 and record["query_stride"] == 2
    assert record["key_positions"] == list(range(0, 129, 2)) and record["sampled"]
    assert sum(record["mean_key_mass"]["returned_rows"]) == pytest.approx(65 / 129)


def test_declared_router_preserves_typed_output_paths_and_skips_unlabelled_values():
    class Router(torch.nn.Module):
        def forward(self, hidden):
            return {
                "router_probs": hidden,
                "expert_ids": torch.tensor([3, 7]),
                "other": torch.tensor([99]),
                "router_logits": torch.tensor([False]),
            }

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
            self.router = Router()

    network = Network()
    layers = LayerTrace({"unet": network}, "unet", {}, [])
    layers.set_step(8, 0.5)
    runtime = {}
    with observe_routing(layers, runtime):
        network.router(torch.tensor([0.25, 0.75]))
    router = runtime["routing"]["routers"][0]
    assert router["path"] == "unet.router" and router["status"] == "observed"
    assert not network.router._forward_hooks
    emitted = {r["output_path"]: r for r in router["observations"][0]["fields"]}
    assert set(emitted) == {"/key:router_probs", "/key:expert_ids"}
    assert emitted["/key:router_probs"]["values"] == [0.25, 0.75]
    assert emitted["/key:expert_ids"]["values"] == [3, 7]


def test_partial_and_failed_forwards_restore_eager_method_and_hooks():
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn2 = Attention(query_dim=8, cross_attention_dim=8, heads=2, dim_head=4)
            self.num_experts = 2
            self.router = torch.nn.Linear(2, 2)

    network = Network()
    layers = LayerTrace({"unet": network}, "unet", {}, [])
    runtime = {}
    with pytest.raises(RuntimeError), observe_routing(layers, runtime):
        network.router(torch.ones(5))  # shape mismatch after the pre-hook
    assert "get_attention_scores" not in vars(network.attn2)
    assert not network.attn2._forward_pre_hooks and not network.router._forward_hooks
    row = runtime["routing"]["routers"][0]
    assert row["forward_calls"] == 1 and row["status"] == "no_completed_return"


def test_router_in_text_encoder_uses_its_registry_path_without_a_denoising_timestep():
    encoder = torch.nn.Module()
    encoder.experts = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    encoder.gate = torch.nn.Identity()
    denoiser = torch.nn.Identity()
    layers = LayerTrace({"unet": denoiser, "text_encoder": encoder}, "unet", {}, [])
    layers.set_step(8, 0.5)
    runtime = {}
    with observe_routing(layers, runtime):
        encoder.gate({"expert_ids": torch.tensor([0, 1])})
    router = runtime["routing"]["routers"][0]
    assert router["path"] == "text_encoder.gate"
    assert router["observations"][0]["timestep"] is None
    assert router["observations"][0]["noise_level"] is None
