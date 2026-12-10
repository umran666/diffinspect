"""Scalar sites are reported as ineligible, and the tool's own trial errors stay readable."""

import json
from pathlib import Path

import pytest

from diffinspect import causal
from diffinspect.cli import main
from diffinspect.privacy import digest_text, protect_trial
from diffinspect.records import read_json

SAMPLES = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"


@pytest.mark.parametrize(("layout", "expected"), [
    ("channel_grid_v1/whole_output/scalar/axis=0/width=1", 1),
    ("channel_grid_v1/whole_output/1/axis=0/width=1", 1),
    ("channel_grid_v1/whole_output/8/axis=0/width=8", 8),
    ("channel_grid_v1/cfg_conditioned/1x4x8x8/axis=1/width=4", 256),
    ("channel_grid_v1/whole_output/1x1x16x16/axis=1/width=1", 256),
    ("unknown/layout", None),
    (None, None),
])
def test_selected_elements_follow_the_recorded_layout(layout, expected):
    assert causal.selected_elements({"directional_layout": layout}) == expected


@pytest.fixture(scope="module")
def shapes_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes")
    trace, comp = root / "trace.json", root / "comparison.json"
    # The README CPU quickstart.
    assert main(["inspect", "--model", "fixture:shapes", "--prompts", str(SAMPLES),
                 "--steps", "4", "--threads", "1", "--out", str(root), "--quiet"]) == 0
    assert main(["trace-causal", "--trace", str(trace), "--comparison", str(comp),
                 "--replay-prompts", str(SAMPLES), "--out", str(root / "intervention")]) == 0
    return root, trace, comp, root / "intervention" / "causal.json"


def test_scalar_site_is_ineligible_instead_of_interrupted(shapes_run):
    root, trace, comp, path = shapes_run
    result = read_json(path)
    ineligible, = result["ineligible_candidates"]
    assert ineligible["module"] == "denoiser.mid_block" and ineligible["stream"] == "module_output"
    assert ineligible["selected_elements"] == 1
    assert ineligible["reason"] == causal.INELIGIBLE_SCALAR
    assert {t["site"]["module"] for t in result["trials"]} == {"denoiser.mid_block.response"}
    assert result["qualified_candidates"] == result["planned_candidates"] == 1
    assert not any(t.get("error_type") for t in result["trials"])
    assert len(result["supported_trial_ids"]) == result["tested_trials"] == 3

    out = root / "report"
    assert main(["report", "--trace", str(trace), "--comparison", str(comp),
                 "--causal", str(path), "--out", str(out)]) == 0
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert "3/3 restoration trials supported a causal contribution" in markdown
    assert "`denoiser.mid_block`, denoiser.mid_block / module_output / directional" in markdown
    assert "Not tested. The selected activation has 1 element, so it cannot" in markdown
    assert "Trial interrupted" not in markdown


@pytest.mark.parametrize("change", ["drop", "empty", "elements"])
def test_report_rejects_an_edited_ineligible_list(shapes_run, tmp_path, change, capsys):
    _, trace, comp, path = shapes_run
    edited = read_json(path)
    if change == "drop":
        # Without the field the result is validated as a legacy plan, which nominated the scalar site.
        del edited["ineligible_candidates"]
    elif change == "empty":
        edited["ineligible_candidates"] = []
    else:
        edited["ineligible_candidates"][0]["selected_elements"] = 2
    copy = path.parent / f"edited-{change}.json"  # Arm image paths resolve beside the result.
    copy.write_text(json.dumps(edited), encoding="utf-8")
    assert main(["report", "--trace", str(trace), "--comparison", str(comp),
                 "--causal", str(copy), "--out", str(tmp_path / "report")]) == 2
    assert "disagree" in capsys.readouterr().err


def _trial(reason):
    return {"receiver_case": "case", "prompt": "Draw a cobalt bell icon.", "error_type": "ValueError",
            "reason": reason, "arms": {}}


@pytest.mark.parametrize("reason", sorted(causal.TRIAL_ERROR_MESSAGES))
def test_private_trials_keep_fixed_internal_errors_in_plaintext(reason):
    trial = _trial(reason)
    protect_trial(trial, {"case": "d" * 64}, causal.TRIAL_ERROR_MESSAGES)
    assert trial["reason"] == reason and "error_detail_sha256" not in trial
    assert trial["prompt"] == "sha256:" + "d" * 64


@pytest.mark.parametrize("reason", [
    "Incomplete trial arm: tokenizer rejected 'Draw a cobalt bell icon.'",
    "CUDA error while processing Draw a cobalt bell icon.",
])
def test_private_trials_digest_messages_that_can_carry_user_text(reason):
    trial = _trial(reason)
    protect_trial(trial, {"case": "d" * 64}, causal.TRIAL_ERROR_MESSAGES)
    assert trial["error_detail_sha256"] == digest_text(reason)
    assert trial["reason"] == "Trial interrupted by ValueError. See the error detail digest."
    assert "cobalt" not in json.dumps(trial)


def test_every_fixed_trial_error_is_on_the_plaintext_list():
    """Literal messages raised inside the trial loop must stay in TRIAL_ERROR_MESSAGES."""
    import ast
    import inspect
    import textwrap

    from diffinspect import adapters

    sources = [inspect.getsource(causal._TrialHooks), inspect.getsource(causal._experiment),
               inspect.getsource(adapters.CausalNomination)]
    literals = set()
    for source in sources:
        for node in ast.walk(ast.parse(textwrap.dedent(source))):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
                message = node.exc.args[0]
                if isinstance(message, ast.Constant) and isinstance(message.value, str):
                    literals.add(message.value)
    assert literals and literals <= causal.TRIAL_ERROR_MESSAGES
