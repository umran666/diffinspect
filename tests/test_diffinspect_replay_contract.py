"""Check that replay reads coordinates and branches from the installed adapter."""

from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from diffinspect.adapters import causal_nomination
from diffinspect.causal import _TrialHooks
from diffinspect.cli import main
from diffinspect.fixtures import FixtureBackend
from diffinspect.records import file_hash, json_bytes, read_json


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


@pytest.mark.parametrize(("legacy", "fail"), [(False, False), (False, True), (True, False)],
                         ids=["recorded", "interrupted", "legacy-missing"])
def test_cli_replay_uses_recorded_cpu_threads_and_restores_caller(tmp_path, monkeypatch, legacy, fail, capsys):
    archive = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/two-stage/shapes.zip"
    with ZipFile(archive) as source:
        source.extractall(tmp_path)
    trace_path, comparison_path = (tmp_path / name for name in ("trace.json", "comparison.json"))
    trace = read_json(trace_path)
    assert trace["code"]["torch_threads"] == 1
    if legacy:
        del trace["code"]["torch_threads"]
        trace_path.write_bytes(json_bytes(trace))
        comparison = read_json(comparison_path)
        comparison["trace_sha256"] = file_hash(trace_path)
        comparison_path.write_bytes(json_bytes(comparison))

    original = FixtureBackend.run_replay
    observed_threads = []

    def observed_replay(self, *args, **kwargs):
        observed_threads.append(torch.get_num_threads())
        if fail and len(observed_threads) == 2:
            raise OSError("injected replay interruption")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(FixtureBackend, "run_replay", observed_replay)
    caller_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        out = tmp_path / "rerun"
        code = main(["trace-causal", "--trace", str(trace_path), "--comparison", str(comparison_path),
                     "--top-k", "1", "--max-pairs", "1", "--random-controls", "1", "--out", str(out)])
        expected = 2 if legacy else 1
        assert torch.get_num_threads() == 2
        assert code == (2 if fail else 0)
        if fail:
            assert "injected replay interruption" in capsys.readouterr().err
            assert not (out / "causal.json").exists()
        else:
            receipt = read_json(out / "causal.json")
            assert receipt["tested_trials"] == 1 and receipt["source"]["torch_threads"] == expected
        assert observed_threads == [expected] * (2 if fail else 4)
    finally:
        torch.set_num_threads(caller_threads)


def test_replayed_image_keeps_recorded_png_when_only_the_encoder_differs(tmp_path):
    import io

    import numpy as np
    from PIL import Image

    from diffinspect.records import store_image

    pixels = np.arange(36 * 36 * 3, dtype=np.uint8).reshape(36, 36, 3)
    # A different zlib build (e.g. zlib versus zlib-ng) emits other bytes for the same pixels.
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", compress_level=1)
    reference = tmp_path / "recorded.png"
    reference.write_bytes(buffer.getvalue())
    fresh = store_image(pixels, tmp_path / "fresh")
    assert fresh["sha256"] != file_hash(reference)

    kept = store_image(pixels, tmp_path / "replay", reference)
    assert kept["sha256"] == file_hash(reference)
    assert (tmp_path / "replay" / kept["path"]).read_bytes() == reference.read_bytes()

    changed = pixels.copy()
    changed[0, 0, 0] ^= 1
    other = store_image(changed, tmp_path / "changed", reference)
    assert other["sha256"] != file_hash(reference)
    assert store_image(pixels, tmp_path / "missing", tmp_path / "absent.png") == fresh
