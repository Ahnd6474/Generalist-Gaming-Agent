"""Reuse a completed audit only when SHA identity, path, size and mtime agree."""

from __future__ import annotations

import json

from . import full_corpus as fc
from . import native_data as nd


def audit_matches(root, entry):
    path = fc.source_path(root, entry)
    report = root / "data/audit/results" / (entry["id"] + ".json")
    if not report.is_file():
        return False
    audit = json.loads(report.read_text())
    st = path.stat()
    return (
        audit.get("status") in {"pass", "filtered"}
        and audit.get("path") == entry["path"]
        and audit.get("sha256") == entry["sha256"]
        and audit.get("size") == st.st_size
        and audit.get("mtime_ns") == st.st_mtime_ns
    )


class AuditedGuard(fc.Guard):
    def verify(self, entry):
        if entry["id"] not in self.verified and audit_matches(self.root, entry):
            self.verified.add(entry["id"])
            self.verification = "audited_sha_size_mtime"
        else:
            self.verification = "full_sha256"
            return super().verify(entry)
        path = fc.source_path(self.root, entry)
        overlay = (
            nd.policy_overlay(nd.confined(self.root / "data", entry["overlay"]))
            if entry.get("overlay")
            else (set(), [], {})
        )
        return path, overlay
