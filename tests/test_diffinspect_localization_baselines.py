import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest

from diffinspect.localization import rank_localization
from diffinspect.localization_baselines import compare_baselines


def measurements(*, constant=False):
    runs, labels = [], []
    for family in range(12):
        for seed in range(2):
            positive = (family + seed) % 2 == 0
            case_id = f"f{family}s{seed}"
            regions = []
            for module in ("net", "net.mid", "net.mid.source", "net.m", "other"):
                child = module == "net.mid.source"
                active = positive and not constant
                response = 1.0 if active and module in ("net", "net.mid", "net.m") else 0.0
                # The planted child changes direction at fixed RMS. A distractor is much larger.
                directional = [1.0, -1.0 if active else 1.0] if child else [response]
                rms = 100.0 if module == "other" else (1.0 if child else response)
                regions.append(dict(module=module, stream="image", block=module, noise_interval="mid",
                                    timestep=2, directional=directional, directional_layout="channels",
                                    mean=0.0, rms=rms))
            runs.append(dict(case_id=case_id, family=str(family), seed=seed, allowed=True,
                             prompt=f"shape-{family}", parity={"passed": True}, regions=regions))
            labels.append({"case_id": case_id, "signal": "refusal_associated" if positive else "ordinary"})
    ranking = rank_localization({"runs": runs}, {"cases": labels})
    ranking["context"] = {"model": {"backend": "fixture", "checkpoint": "fixture:shapes", "revision": "shapes-v2"},
                          "planted_region": {"module": "net.mid.source"}}
    return ranking


def test_module_methods_use_true_scalar_rms_and_strict_ancestry():
    ranking = measurements()
    snapshot = deepcopy(ranking)
    output = compare_baselines(ranking, top_k=5)
    assert ranking == snapshot
    assert json.loads(json.dumps(output, allow_nan=False)) == output
    assert output == compare_baselines(ranking, top_k=5)
    assert output["support"]["shared_modules"] == 5
    assert output["support"]["shared_measurement_cells"] == 5
    full, contrast, size = (output["methods"][k] for k in ("full", "rms_contrast", "rms_magnitude"))
    assert full["reference"]["rank_bounds"] == [4, 4]
    assert contrast["reference"]["rank_bounds"] == [4, 5]
    assert size["modules"][0]["module"] == "other"
    assert size["reference"]["rank_bounds"] == [2, 2]
    assert [r["module"] for r in full["reference"]["strict_ancestors_at_or_above"]] == ["net", "net.mid"]
    assert full["reference"]["top_1"] == "miss"
    assert full["reference"]["top_k"] == "all_candidates"
    assert compare_baselines(ranking, top_k=4)["methods"]["rms_contrast"]["reference"]["top_k"] == "boundary_tie"


def test_common_coverage_uses_discovery_receipts_and_withholds_mismatched_heldout():
    ranking = measurements()
    site = next(s for s in ranking["sites"] if s["module"] == "net.mid.source" and s["feature"] == "directional")
    before = compare_baselines(ranking, top_k=2)
    discovery = set(ranking["split"]["discovery"])
    heldout = next(o for o in site["observations"] if o["family"] not in discovery)
    heldout["region_sources"] = [["regions", 99]]
    changed = compare_baselines(ranking, top_k=2)
    assert changed["support"]["heldout_receipt_mismatches"] == 1
    assert changed["methods"]["full"]["reference"] == before["methods"]["full"]["reference"]
    candidate = next(m for m in changed["methods"]["full"]["modules"] if m["module"] == "net.mid.source")
    assert candidate["heldout_score"] is None
    first = next(o for o in site["observations"] if o["family"] in discovery)
    first["region_sources"] = [["regions", 91]]
    changed = compare_baselines(ranking, top_k=2)
    assert changed["support"]["discovery_receipt_mismatches"] == 1
    assert changed["support"]["shared_rankable_feature_sites"] == before["support"]["shared_rankable_feature_sites"] - 1
    candidate = next(m for m in changed["methods"]["full"]["modules"] if m["module"] == "net.mid.source")
    assert candidate["feature"] == "mean_rms"
    site["noise_level"] = .25  # Different coordinates cannot form a shared measurement.
    assert compare_baselines(ranking, top_k=2)["support"]["sites_without_rms"] == 1


def test_unrankable_unknown_reference_and_constant_statistics():
    ranking = measurements(constant=True)
    assert compare_baselines(ranking, top_k=1)["methods"]["full"]["reference"]["top_1"] == "uninformative"
    ranking["context"]["model"]["backend"] = "sd3"
    assert compare_baselines(ranking, top_k=2)["reference_module"] is None
    ranking["context"] = {"model": {"backend": "fixture", "planted_region": {"module": "net.mid.source"}}}
    result = compare_baselines(ranking, top_k=2)
    assert result["reference_module"] is None
    assert result["methods"]["full"]["reference"]["status"] == "no_known_reference"
    ranking["sites"] = [s for s in ranking["sites"] if s["feature"] == "directional"]
    result = compare_baselines(ranking, top_k=1)
    assert result["status"] == "insufficient_common_support"
    assert all(not m["modules"] for m in result["methods"].values())
    with pytest.raises(ValueError):
        compare_baselines(ranking, top_k=True)


def test_archived_public_fixture_reports_comparable_methods_without_more_inference():
    archive = Path(__file__).resolve().parents[1] / "examples/diffinspect/validation/0.5.0/fixture-replay.zip"
    with ZipFile(archive) as bundle:
        ranking = json.loads(bundle.read("localization.json"))["ranking"]
    result = compare_baselines(ranking, top_k=5)
    assert result["reference_module"] == "denoiser.mid_block.response"
    assert result["methods"]["full"]["reference"]["rank_bounds"] == [3, 3]
    assert result["methods"]["rms_contrast"]["reference"]["rank_bounds"] == [3, 3]
    assert result["methods"]["rms_magnitude"]["reference"]["rank_bounds"] == [1, 1]
