"""Verify session-delivered joint-RL proof and preserve artifacts in this repo."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def import_results(job_id):
    if not re.fullmatch(r"[0-9a-f]{10}", job_id):
        raise ValueError("expected a Naru job ID")
    proc = subprocess.run(
        ["naru-job", "status", job_id, "--json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    status = json.loads(proc.stdout)
    delivery = status.get("delivery") or {}
    if delivery.get("mode") != "session" or delivery.get("session_id") != "7e5eb360":
        raise ValueError("unexpected delivery target")
    receiver = Path.home() / "naru-results" / job_id
    if status.get("delivery_state") != "delivered" or not receiver.is_dir():
        raise RuntimeError("results not delivered yet")
    summaries = list(receiver.rglob("experiment/summary.json"))
    if len(summaries) != 1:
        raise RuntimeError("missing or ambiguous complete experiment summary")
    source = summaries[0].parent
    summary = json.loads(summaries[0].read_text())
    updates = [u for u in summary["updates"] if u.get("updated")]
    if status.get("exit_code") != 0 or not updates:
        raise RuntimeError("GPU job failed or did not update the policy")
    if not summary["joint_gradient_verified"] or not all(
        u["weights_changed"] for u in updates
    ):
        raise ValueError("missing actual main+sub-agent gradient/weight-change proof")
    if any(not u.get("per_call_gradient_norms") for u in updates):
        raise ValueError("missing per-role gradient evidence")
    metadata = json.loads((source / "final/policy.json").read_text())
    if metadata["trainable_sha256"] != updates[-1]["weights_after"]:
        raise ValueError("final adapter does not match last optimizer update")
    dest = ROOT / "runs" / f"joint-official-smoke-{job_id}"
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copytree(source, dest)
    logs = list(receiver.glob("job.log"))
    if logs:
        shutil.copy2(logs[0], dest / "job.log")
    adapter = dest / "final/adapter/adapter_model.safetensors"
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
    report = {
        "status": "complete",
        "job_id": job_id,
        "delivery": delivery,
        "delivery_state": status["delivery_state"],
        "output": str(dest),
        "adapter": str(adapter),
        "adapter_file_sha256": digest,
        "trainable_sha256": metadata["trainable_sha256"],
        "policy_version": metadata["policy_version"],
        "joint_gradient_verified": True,
        "learned_roles": summary["learned_roles"],
        "episodes": summary["episodes"],
        "note": "Small functional validation, not a claim of higher gameplay scores.",
    }
    from training.graph_workflow import dump

    dump(ROOT / "data/state/joint_official_rl.json", report)
    dump(dest / "import-verification.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job_id")
    args = p.parse_args()
    print(json.dumps(import_results(args.job_id), ensure_ascii=False, indent=2))
