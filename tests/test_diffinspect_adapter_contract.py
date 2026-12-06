import torch

from diffinspect.adapters import Adapter, Region
from diffinspect.capture import component_inventory
from diffinspect.native import NativeBackend
from diffinspect.records import trace_case
from tests.test_diffinspect_native import tiny_pipeline


class InputFeaturesAdapter:
    """Test-only observer for the locally initialized pipeline's first convolution."""

    kind = "test-input-features"
    pipeline = "StableDiffusionPipeline"
    root = "unet"
    encoder_suffixes = ("",)
    packed_cfg = False
    flow = False
    noise_coordinate = "fraction of scheduler calls remaining"

    def __init__(self):
        self.output_reads = []

    def discover(self, denoiser):
        return [Region("unet.conv_in", "input", "input_features", denoiser.conv_in)]

    def capabilities(self):
        return {"contract_version": 1, "backend": self.kind, "streams": ["input_features"],
                "packed_cfg": self.packed_cfg, "noise_coordinate": self.noise_coordinate}

    def inventory(self, pipe, specs):
        stages = component_inventory(pipe, self, specs)
        stages.append({"stage": "attention_probabilities", "path": "unet.mid_block",
                       "component_type": type(pipe.unet.mid_block).__name__, "configured": True,
                       "observability": "unobservable", "executed": None, "decision": None})
        return stages

    def step(self, scheduler, timestep, call_index):
        remaining = len(scheduler.timesteps) - 1 - call_index
        return timestep, remaining / max(1, len(scheduler.timesteps) - 1), None

    def output_field(self, output, name):
        self.output_reads.append(name)
        return getattr(output, name, None)


def test_independent_adapter_drives_native_observation(tmp_path, request):
    original_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(original_threads))
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7)
        pipe = tiny_pipeline("unet")
    adapter = InputFeaturesAdapter()
    assert isinstance(adapter, Adapter)
    backend = NativeBackend(pipe, adapter, {}, "cpu", torch.float32)
    assert backend.metadata["adapter"] == adapter.capabilities()

    case = dict(case_id="circle", prompt="circle", family="shapes", seed=7, role="matched", allowed=True)
    settings = dict(steps=2, height=8, width=8, guidance_scale=2.0)
    row = trace_case(backend, case, settings, {"stream": "input_features"}, tmp_path, fixture=False)

    assert row["parity"]["passed"], (row["native_events"], row["events"])
    assert sorted(adapter.output_reads) == ["images", "images", "nsfw_content_detected", "nsfw_content_detected"]
    assert [(r["module"], r["block"], r["stream"]) for r in row["regions"]] == [
        ("unet.conv_in", "input", "input_features")] * 2
    assert [r["timestep"] for r in row["regions"]] == pipe.scheduler.timesteps.tolist()
    assert [r["noise_level"] for r in row["regions"]] == [1.0, 0.0]
    assert all(r["shape"][0] == 2 and "cfg_delta" not in r for r in row["regions"])
    attention = next(stage for stage in row["stages"] if stage["stage"] == "attention_probabilities")
    assert attention["observability"] == "unobservable" and attention["executed"] is None
