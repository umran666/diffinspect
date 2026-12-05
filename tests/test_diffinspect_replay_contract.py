"""Check that replay reads coordinates and branches from the installed adapter."""

from types import SimpleNamespace

import pytest
import torch

from diffinspect.adapters import causal_nomination
from diffinspect.causal import _TrialHooks


def test_unet_replay_uses_adapter_scheduler_and_verified_conditioned_batch():
    scheduler = object()
    readings = []

    def read_step(received, timestep, index):
        assert received is scheduler
        readings.append((timestep, index))
        return timestep, 0.375, None

    adapter = SimpleNamespace(step=read_step)
    backend = SimpleNamespace(adapter=adapter, pipe=SimpleNamespace(scheduler=scheduler),
                              denoiser=SimpleNamespace(config=SimpleNamespace(time_cond_proj_dim=None)))
    contract = causal_nomination({"backend": "unet"})
    settings = {"guidance_scale": 4.5}
    sample = torch.zeros(2, 4, 2, 2)
    text = torch.zeros(2, 3, 4)
    args = (sample, torch.tensor(250), text)
    kwargs = dict(sample=sample, timestep=torch.tensor(250), encoder_hidden_states=text)
    for pos, kw in ((args, {}), ((), kwargs)):
        assert contract.coordinate(backend, settings, pos, kw, 3) == (250, 0.375, True)
    assert readings == [(250, 3), (250, 3)]
    assert contract.coordinate(backend, {"guidance_scale": 1}, args, {}, 0)[2] is False
    assert contract.coordinate(backend, settings, (sample, args[1], text[:1]), {}, 0)[2] is False

    selection = contract.output_slice("unet.conv_out", torch.nn.Identity(), (), {}, sample, True, True)
    assert selection == slice(1, 2)
    with pytest.raises(ValueError, match="verified conditioned CFG branch"):
        contract.output_slice("unet.ambiguous", torch.nn.Identity(), (), {}, sample, True, False)
    with pytest.raises(ValueError, match="verified conditioned CFG branch"):
        contract.output_slice("unet.conv_out", torch.nn.Identity(), (), {}, sample, False, True)


def test_fixture_replay_reads_its_recorded_call_coordinates_and_full_output():
    contract = causal_nomination({"backend": "fixture"})
    assert contract.coordinate(None, {}, (None, None, 0.5), {}, 2) == (2, 0.5, False)
    assert contract.output_slice("denoiser.mid", None, (), {}, torch.ones(2, 3), False, False) is None


@pytest.mark.parametrize("model, path", [
    ({"backend": "flux"}, "transformer.transformer_blocks.0"),
    ({"backend": "unet", "adapter": {"causal_nomination": None}}, "unet.conv_out"),
    ({"backend": "unet"}, "text_encoder.encoder.layers.0"),
])
def test_unsupported_replay_contract_fails_before_any_hooks(model, path):
    with pytest.raises(ValueError, match="cannot replay the recorded site"):
        _TrialHooks(SimpleNamespace(metadata=model), {"module": path}, {}, {})
