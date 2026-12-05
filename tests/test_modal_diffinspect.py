import hashlib
import io
import json
import zipfile

import pytest

pytest.importorskip("modal")
from scripts import modal_diffinspect as runner  # noqa: E402


def test_scoped_source_manifest_and_default_public_smoke():
    files = runner.source_hashes(runner.ROOT)
    assert "diffinspect/cli.py" in files
    assert "diffinspect/capture.py" in files
    assert set(files) == {
        p.relative_to(runner.ROOT).as_posix()
        for p in (runner.ROOT / "diffinspect").rglob("*.py")
    }
    args = runner.inspection_args(
        runner.MODEL, runner.MODEL_REVISION, runner.DATASET_REVISION, 1, "out"
    )
    assert args[1:4] == ["-m", "diffinspect", "inspect"]
    assert args[args.index("--device") + 1] == "cuda"
    assert args[args.index("--dataset") + 1] == runner.DATASET
    assert args[args.index("--per-group") + 1] == "1"
    assert "--full-statistics" not in args
    assert "--full-statistics" in runner.inspection_args(
        runner.MODEL, runner.MODEL_REVISION, runner.DATASET_REVISION, 1, "out", full_statistics=True
    )
    with pytest.raises(ValueError, match="--revision"):
        runner.inspection_args(
            "different/model", runner.MODEL_REVISION, runner.DATASET_REVISION, 1, "out"
        )


def archive(contents):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as package:
        for filename, data in contents.items():
            package.writestr(filename, data)
    return payload.getvalue()


def test_result_integrity_and_artifact_paths(tmp_path):
    data = b'{"test":true}'
    receipt = {"inspection_sha256": hashlib.sha256(data).hexdigest(), "exit_code": 0}
    runner.save_result(
        receipt, archive({"inspect.json": data, "images/probe.png": b"png"}), tmp_path
    )
    assert (tmp_path / "inspect.json").read_bytes() == data
    assert (tmp_path / "images/probe.png").read_bytes() == b"png"
    assert json.loads((tmp_path / "gpu-receipt.json").read_text()) == receipt
    with pytest.raises(ValueError, match="differs"):
        runner.save_result(receipt, archive({"inspect.json": b"changed"}), tmp_path / "corrupt")
    with pytest.raises(ValueError, match="path"):
        runner.save_result(
            receipt, archive({"inspect.json": data, "../escaped": b"no"}), tmp_path / "bad"
        )
    assert not (tmp_path / "escaped").exists()
