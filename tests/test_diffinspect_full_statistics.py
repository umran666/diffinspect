import math

import pytest
import torch
from torch import nn

from diffinspect.layers import LayerTrace
from diffinspect.records import json_bytes


def test_full_statistics_capture_rare_values_in_each_selected_leaf():
    root = nn.Identity()
    large = torch.zeros((1024, 512), dtype=torch.float16).T
    large[1, 3] = 96
    integers = torch.zeros(4097, dtype=torch.int64)
    integers[7] = 2**60 + 1
    results = []
    for full in (False, True):
        trace = LayerTrace({"net": root}, None, {"full_statistics": full}, [])
        with trace.capture():
            root((large, [-large, integers]))
        results.append(trace)
    sampled, full = results
    assert sampled.regions[0]["mean"] == 0
    by_stream = {r["stream"]: r for r in full.regions}
    primary = by_stream["module_output"]
    assert primary["mean"] == 96 / large.numel()
    assert primary["rms"] == pytest.approx(96 / math.sqrt(large.numel()))
    assert primary["minimum"] == 0 and primary["maximum"] == 96
    assert primary["exact_calls"] == 1 and primary["sampled_calls"] == 0
    assert primary["sampled_elements"] == primary["source_elements"] == large.numel()
    assert by_stream["output_leaf/index:1/index:0"]["minimum"] == -96
    ids = next(x for x in full.rows[0]["output_leaves"] if x["kind"] == "integer")
    assert ids["sample_max"] == 2**60 + 1
    assert ids["sampled_elements"] == ids["source_elements"] == integers.numel()
    assert full.scope["scalar_statistics"] == "full"


def test_full_statistics_exposes_off_grid_nonfinite_and_preserves_finite_extrema():
    module = nn.Identity()
    x = torch.zeros(8192)
    x[[3, 5, 7]] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    trace = LayerTrace({"net": module}, None, {"full_statistics": True}, [])
    with trace.capture():
        module(x)
        module(torch.full_like(x, 7))
    (row,) = trace.regions
    assert row["mean"] is None and row["rms"] is None
    assert row["nonfinite_elements"] == 3 and row["nonfinite_calls"] == 1
    assert (row["minimum"], row["maximum"]) == (0, 7)
    assert json_bytes(row)
