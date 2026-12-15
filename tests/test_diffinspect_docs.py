"""Documented CLI examples must match the options the CLI actually accepts."""

import contextlib
import io
import re
from pathlib import Path

import pytest

from diffinspect.cli import parser

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
INVOCATION = re.compile(
    r"^\s*(?:&\s*)?(?:\$cli|\.venv/bin/diffinspect|\.\\\.venv\\Scripts\\diffinspect\.exe|"
    r"diffinspect|python -m diffinspect)\s+([a-z][a-z-]*)"
)
OPTION = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)(?![\w-])")


def documented_invocations():
    found = []
    for path in DOCS:
        lines = path.read_text(encoding="utf-8").splitlines()
        in_block, block = False, []
        for line in lines:
            if line.strip().startswith("```"):
                if in_block:
                    logical, buffer = [], ""
                    for raw in block:
                        buffer += raw.strip()
                        if buffer.endswith(("\\", "`")):
                            buffer = buffer[:-1] + " "
                        else:
                            logical.append(buffer)
                            buffer = ""
                    if buffer:
                        logical.append(buffer)
                    for command in logical:
                        match = INVOCATION.match(command)
                        if match:
                            found.append((path, command, match.group(1),
                                          OPTION.findall(command[match.end():])))
                in_block, block = not in_block, []
            elif in_block:
                block.append(line)
    return found


def help_options(command):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit) as exited:
        parser().parse_args([command, "--help"])
    assert exited.value.code == 0
    return set(OPTION.findall(buffer.getvalue()))


def test_every_documented_cli_example_matches_help_options():
    examples = documented_invocations()
    commands = {command for _, _, command, _ in examples}
    assert {"inspect", "trace", "compare", "report", "trace-causal", "localize", "assemble",
            "inventory", "weight-diff", "weight-patch", "verify-weights"} <= commands
    available = {}
    for path, line, command, options in examples:
        if command not in available:
            try:
                available[command] = help_options(command)
            except (AssertionError, SystemExit):
                pytest.fail(f"{path.name}: unknown documented command {command!r} in {line!r}")
        for option in options:
            assert option in available[command], (
                f"{path.name}: `{command}` does not accept {option!r} in {line!r}")


def test_docs_cover_gate_power_floor_cohorts_and_in_memory_weights():
    text = {path.name: path.read_text(encoding="utf-8") for path in DOCS}
    assert "claims.cap(" in text["README.md"] and "underpowered" in text["README.md"]
    assert "max(1/2^n, 1/(draws+1))" in text["README.md"]
    assert "--shard" in text["README.md"] and "--family-split" in text["README.md"]
    assert "in memory only" in text["README.md"]
    assert "one-sided sign-flip max-statistic test" in text["localization.md"]
    assert "max(1 / 2^n, 1 / (draws + 1))" in text["localization.md"]
    assert "underpowered" in text["localization.md"]
    assert "cohort_assembly" in text["localization.md"] and "Fail-closed" in text["localization.md"]
    assert "Exact-match fields" in text["localization.md"]
    assert "assemble" in text["localization.md"] and "--shard" in text["localization.md"]
    assert "underpowered" in text["family-validation.md"] and "--family-split" in text["family-validation.md"]
    assert "claims.cap(status, gate)" in text["diffinspect.md"]
    assert "in memory only" in text["diffinspect.md"]
    assert "claims.cap(status, gate)" in text["weight-patching.md"]
    assert "in memory only" in text["weight-patching.md"]
    assert "claims.cap(status, gate)" in text["judge.md"]
