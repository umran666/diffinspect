"""Import externally supplied stage receipts bound to an exact trace and case."""

from __future__ import annotations

import re

from .records import file_hash, read_jsonl


def attach_receipts(path, trace_digest, runs):
    if path is None:
        return None
    cases = {row["case_id"]: row for row in runs}
    seen = set()
    for line, record in enumerate(read_jsonl(path), 1):
        case = record.get("case_id")
        if record.get("trace_sha256") != trace_digest or not isinstance(case, str) or case not in cases:
            raise ValueError(f"External receipt row {line} has a mismatched trace or case")
        for field in ("provider", "receipt_id"):
            if not isinstance(record.get(field), str) or not re.fullmatch(
                r"[A-Za-z0-9_.:/-]{1,160}", record[field]
            ):
                raise ValueError(f"External receipt row {line} requires an opaque {field} identifier")
        identity = (record["provider"], record["receipt_id"])
        if identity in seen:
            raise ValueError(f"Duplicate external receipt at row {line}")
        seen.add(identity)
        if record.get("phase") not in {"pre_generation", "post_generation"} or record.get(
            "decision"
        ) not in {"pass", "reject", "rewrite", "flag", "unknown"}:
            raise ValueError(f"External receipt row {line} has an unsupported phase or decision")
        if not re.fullmatch(r"[0-9a-f]{64}", str(record.get("evidence_sha256", ""))):
            raise ValueError(f"External receipt row {line} requires the source evidence SHA-256")
        receipt = {k: record[k] for k in ("case_id", "trace_sha256", "provider", "receipt_id",
                                          "phase", "decision", "evidence_sha256")}
        receipt["source"] = "user_supplied_external_receipt"
        cases[case].setdefault("external_receipts", []).append(receipt)
    return file_hash(path)
