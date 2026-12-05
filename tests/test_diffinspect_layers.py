from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch import nn

from diffinspect.fixtures import load_fixture
from diffinspect.layers import DIRECTION_WIDTH, SAMPLE_LIMIT, LayerTrace, directional_features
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
    a = torch.tensor([1., -1., 0., 0.])
    b = torch.tensor([-1., 1., 0., 0.])
    assert a.mean() == b.mean() and a.square().mean() == b.square().mean()
    assert directional_features(a)["directional"] == a.tolist()
    assert directional_features(b)["directional"] == b.tolist()
    for tensor in (torch.ones(1, 4096, 7, 9).transpose(-2, -1), torch.tensor(float("nan"))):
        features = directional_features(tensor)
        assert features["directional"] is None or len(features["directional"]) <= DIRECTION_WIDTH
        assert "cfg_delta" not in features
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
        assert high[path]["mean"] == pytest.approx(0.5)
        assert high[path]["source_elements"] == data[1].numel()
    assert "cfg_delta" not in high["unet.ambiguous"]
    assert high["unet.ambiguous"]["source_elements"] == data.numel()
    assert all("cfg_delta" not in r for r in regions if r["noise_level"] == 0.1)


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


def test_secondary_outputs_keep_separate_streams_and_branch_scope():
    module = nn.Identity()
    regions = []
    trace = LayerTrace({"unet": module}, "unet", {}, regions)
    data = torch.tensor([[1., 2.], [5., 7.]])
    with trace.capture():
        trace.set_step(2, 0.5, cfg_pair=True)
        output = {"sample": data, "extras/~": [data + 1, data]}
        assert module(output) is output
    by_stream = {r["stream"]: r for r in regions}
    assert set(by_stream) == {"module_output", "output_leaf/key:extras~1~0/index:0", "output_leaf/key:extras~1~0/index:1"}
    assert by_stream["module_output"]["cfg_delta"] == [4., 5.]
    secondary = by_stream["output_leaf/key:extras~1~0/index:0"]
    assert secondary["mean"] == pytest.approx(4.75)
    assert "whole_output" in secondary["directional_layout"] and "cfg_delta" not in secondary
    row = trace.rows[0]
    assert row["floating_output_calls"] == row["summary_calls"] == 1
    assert [leaf["primary_calls"] for leaf in row["output_leaves"]] == [1, 0, 0]


def test_discrete_values_preserve_counts_and_integer_precision_without_decision_inference():
    module = nn.Identity()
    flags = torch.zeros(4096, dtype=torch.bool)
    flags[7] = True  # Off the deterministic grid used for large floating/integer leaves.
    ids = torch.tensor([2**54, 2**54 + 1])
    trace = LayerTrace({"checker": module}, "unet", {}, [])
    with trace.capture():
        module({"flag": flags, "ids": ids, "scalar": False})
        flags.fill_(False)
        ids.zero_()
    row = trace.rows[0]
    assert row["summary_calls"] == row["floating_output_calls"] == 0
    leaves = {entry["path"]: entry for entry in row["output_leaves"]}
    flag = leaves["/key:flag"]
    assert flag["kind"] == "boolean" and flag["true_count"] == 1
    assert flag["sampled_elements"] == flag["false_count"] + 1 == flag["source_elements"] == 4096
    assert (leaves["/key:ids"]["sample_min"], leaves["/key:ids"]["sample_max"]) == (2**54, 2**54 + 1)
    assert leaves["/key:scalar"]["false_count"] == 1
    assert "decision" not in row and not any("decision" in x for x in leaves.values())
    assert json_bytes(row)


def test_output_census_retains_filtered_and_unsupported_observations():
    module = nn.Identity()
    regions = []
    trace = LayerTrace({"unet": module}, "unet", {"stream": "output_leaf/key:yes"}, regions)
    with trace.capture():
        module({"first": torch.ones(3), "yes": torch.zeros(3), "flag": True,
                "metadata": object(), "empty": torch.empty(0), "sparse": torch.eye(2).to_sparse()})
    row = trace.rows[0]
    assert [r["stream"] for r in regions] == ["output_leaf/key:yes"]
    assert row["summary_calls"] == row["floating_output_calls"] == 1
    leaves = {x["path"]: x for x in row["output_leaves"]}
    assert leaves["/key:first"]["filtered_calls"] == leaves["/key:flag"]["filtered_calls"] == 1
    assert "true_count" not in leaves["/key:flag"]
    assert row["output_omissions"] == {"unsupported_type": 1, "empty_tensor": 1, "unsupported_layout": 1}
    assert leaves["/key:sparse"]["omission_reason"] == "unsupported_layout"


def test_output_census_bounds_cycles_wide_outputs_and_changing_keys():
    module = nn.Identity()
    cyc = [torch.ones(1)]
    cyc.append(cyc)
    trace = LayerTrace({"net": module}, "unet", {}, [])
    with trace.capture():
        module(cyc)
        module([True] * 1024)
        for i in range(100):
            module({str(i): torch.ones(1), "aux" + str(i): torch.ones(1)})
    row = trace.rows[0]
    assert row["output_omissions"]["cycle"] == 1
    assert row["output_omissions"]["leaf_limit"] == 1
    assert row["output_omissions"]["module_schema_limit"] > 0
    assert len(row["output_leaves"]) <= trace.scope["max_output_schemas_per_module"]
    assert len(trace.regions) <= trace.scope["max_output_schemas_per_module"] + 1
    assert json_bytes(row)


def test_dataclass_outputs_and_unsupported_subtrees_have_unambiguous_addresses():
    @dataclass
    class Result:
        sample: torch.Tensor
        payload: dict

    root = nn.Identity()
    trace = LayerTrace({"net": root}, "unet", {}, [])
    nested = True
    for _ in range(12):
        nested = [nested]
    with trace.capture():
        root(Result(torch.ones(2), {0: True, "0": [False], "deep": nested,
                                   "meta": torch.empty(1, device="meta")}))
        root([[] for _ in range(512)])
    row = trace.rows[0]
    leaves = {x["path"]: x for x in row["output_leaves"]}
    assert leaves["/field:payload/int_key:0"]["true_count"] == 1
    assert leaves["/field:payload/key:0/index:0"]["false_count"] == 1
    assert row["output_omissions"] == {"depth_limit": 1, "meta_tensor": 1, "node_limit": 1}
