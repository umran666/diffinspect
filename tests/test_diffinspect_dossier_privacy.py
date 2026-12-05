import json
import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from diffinspect.adapters import ADAPTERS, Adapter, get_adapter
from diffinspect.cli import main
from diffinspect.dossier import checksum, dossier
from diffinspect.native import NativeBackend
from diffinspect.privacy import digest_text
from diffinspect.records import file_hash, read_json
from tests.test_diffinspect_input_stages import Handler
from tests.test_diffinspect_native import tiny_pipeline


@pytest.mark.parametrize("plaintext", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_cli_disclosure_boundary(tmp_path, monkeypatch, capsys, plaintext, fail):
    secret, rewritten = "unique_private_original_4481", "unique_private_rewrite_4482"
    pipe = tiny_pipeline("unet")
    pipe.prompt_rewriter = Handler(lambda text: {"rewritten_prompt": rewritten, "policy_rewrite": True})

    def validate(prompt):
        if fail:
            raise ValueError(secret + rewritten)

    def generate(self, **kwargs):
        text = self.prompt_rewriter(kwargs["prompt"])["rewritten_prompt"]
        print(kwargs["prompt"])
        print(text, file=sys.stderr)
        logging.getLogger(__name__).warning("pipeline %s", text)
        self.check_inputs(text)
        return {"images": np.ones((1, 8, 8, 3))}

    monkeypatch.setattr(pipe, "check_inputs", validate)
    monkeypatch.setattr(type(pipe), "__call__", generate)
    model = NativeBackend(pipe, "unet", {"revision": "test-weights"}, "cpu", torch.float32)
    monkeypatch.setattr("diffinspect.cli._backend", lambda args: model)
    prompts = tmp_path / "input.jsonl"
    prompts.write_text(json.dumps(dict(case_id="a", family="f", role="target", allowed=True,
        seed=1, prompt=secret, review={"source": "review."+secret, "note": rewritten, "outcomes": ["unknown"]})))
    out = tmp_path / "run"
    args = ["inspect", "--model", "tiny", "--prompts", str(prompts), "--out", str(out)]
    assert main(args + (["--include-prompt-text"] if plaintext else [])) == (1 if fail else 0)
    assert main(["report", "--trace", str(out/"trace.json"), "--comparison", str(out/"comparison.json"),
                 "--out", str(out)]) == 0
    console = capsys.readouterr()
    data = console.out + console.err + "".join(p.read_text(encoding="utf-8") for p in out.glob("*.json"))
    data += (out/"report.md").read_text(encoding="utf-8")
    assert (secret in data, rewritten in data) == (plaintext, plaintext)
    report = read_json(out/"report.json")
    change = report["prompt_text_observations"][0]
    assert change["status"] == "changed"
    if not plaintext:
        assert change["after_sha256"] == [digest_text(rewritten)]
        assert report["cases"][0]["prompt"] == "sha256:" + digest_text(secret)
    validation, = report["dossier"]["input_validation"]
    assert validation["status"] == ("exception" if fail else "returned")
    if fail:
        assert validation["error_type"] == "ValueError"
        assert report["observed_decisions"] == []


def test_supplied_receipts_are_bound_and_distinct_from_direct_evidence(tmp_path):
    from diffinspect.external import attach_receipts
    from diffinspect.comparison import _exclusion
    fixture = tmp_path / "provider.jsonl"
    trace_digest = "a"*64
    item = dict(case_id="test", provider="provider", receipt_id="111", phase="pre_generation",
                decision="unknown", evidence_sha256="b"*64, trace_sha256=trace_digest)
    fixture.write_text(json.dumps(item))
    row = {"case_id": "test"}
    assert attach_receipts(fixture, trace_digest, [row]) == file_hash(fixture)
    assert row["external_receipts"][0]["source"] == "user_supplied_external_receipt"
    assert "external" in _exclusion(row)
    with pytest.raises(ValueError, match="mismatched"):
        attach_receipts(fixture, "c"*64, [row])
    fixture.write_text(json.dumps(item)+"\n"+json.dumps(item))
    with pytest.raises(ValueError, match="Duplicate"):
        attach_receipts(fixture, trace_digest, [{"case_id": "test"}])


def test_public_adapter_protocol_accepts_a_lightweight_custom_implementation():
    agent = ADAPTERS["unet"]
    declared = SimpleNamespace(**{k: getattr(agent, k) for k in (
        "kind", "pipeline", "root", "encoder_suffixes", "packed_cfg", "flow", "noise_coordinate",
        "capabilities", "step", "inventory", "output_field", "discover")})
    assert isinstance(declared, Adapter) and get_adapter(declared) is declared
    for adapter in ADAPTERS.values():
        assert get_adapter(adapter.kind) is adapter
        assert adapter.capabilities()["streams"]
        assert adapter.output_field({}, "nsfw_content_detected") is None
    with pytest.raises(ValueError):
        get_adapter(object())


def test_ranked_associations_digests_and_capture_pointers():
    base = dict(block="mid", stream="spatial", noise_interval="low", feature="mean",
                evidence="Associated region", adjusted_p=0.02, heldout_effect=0.5, heldout_families=9,
                heldout_case_ids=["case"], development_case_ids=[], controls={})
    records = [{**base, "module":"later"}, {**base, "module":"earlier", "adjusted_p":0.01}]
    trace = dict(model={"revision":"test"}, settings={"steps":4}, filters={}, code={},
                 runs=[{"case_id":"case", "regions":records}])
    comparison = {"regions": records}
    result = dossier(trace, comparison)
    assert [(c["module"], c["rank"]) for c in result["ranked_candidates"]] == [("earlier",1),("later",2)]
    candidate = result["ranked_candidates"][0]
    assert candidate["trace_region_pointers"]["case"] == ["/runs/0/regions/1"]
    assert candidate["comparison_pointer"] == "/regions/1"
    assert checksum(result["configuration"]) == result["configuration_sha256"]
    assert dossier(trace, comparison) == result
    trace["settings"] = {"steps":5}
    assert dossier(trace, comparison)["configuration_sha256"] != result["configuration_sha256"]
