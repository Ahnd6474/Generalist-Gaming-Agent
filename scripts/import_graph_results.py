"""Validate a completed GPU workflow and rebase its portable node data locally."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from submission.call_graph import AdaptiveRouter, GraphConfig
from training.graph_assessment import summarize
from training.graph_node_sft import command
from training.graph_nodes import prepare
from training.graph_workflow import dump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--name", default="v1")
    a = p.parse_args()
    if not a.name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("invalid version name")
    report = json.loads((a.results / "report.json").read_text())
    if report.get("status") != "complete":
        raise ValueError("workflow is not complete")
    backend = report.get("backend", {})
    if (
        backend.get("quantization") not in {"nf4", "bfloat16"}
        or backend.get("revision") != "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    ):
        raise ValueError(
            "diagnostic/mocked backend is not a production model evaluation"
        )

    if not report.get("router_weights_changed"):
        raise ValueError("router weights did not change")
    if not report.get("corrections") or not sum(
        e["accepted_transitions"] for e in report["corrections"]
    ):
        raise ValueError("no real-model, verified correction data")
    if any(e["status"] != "complete" for e in report["episodes"]):
        raise ValueError("an evaluation episode failed")
    if any(
        e.get("router_update", {}).get("used", 0) == 0
        for e in report["router_training"]
    ):
        raise ValueError("a router episode has no measured reward")
    cfg = GraphConfig.load(a.results / "router-config.json")
    router = AdaptiveRouter(cfg)
    router.load(a.results / "router.json")
    if router.updates < 1 or cfg.explore:
        raise ValueError("invalid deployment router")
    proof = json.loads((a.results / "model-proof.json").read_text())
    adapter = a.bundle / "model/adapter"
    for name, digest in proof["files"].items():
        if hashlib.sha256((adapter / name).read_bytes()).hexdigest() != digest:
            raise ValueError("adapter no longer matches the evaluated model")
    run = ROOT / "runs" / ("graph-curriculum-" + a.name)
    data = ROOT / "data/graph_curriculum" / a.name
    if run.exists() or data.exists():
        raise FileExistsError("use a new result version")
    shutil.copytree(a.results, run / "evaluation")
    shutil.copytree(adapter, run / "model/adapter")
    dump(run / "model/proof.json", proof)
    shutil.copytree(a.results / "node-data", data / "raw")
    manifest = prepare(data / "raw", data / "prepared")
    manifest["student_adapter_sha256"] = proof["files"]["adapter_model.safetensors"]
    manifest["source_report_sha256"] = hashlib.sha256(
        (a.results / "report.json").read_bytes()
    ).hexdigest()
    dump(data / "prepared/manifest.json", manifest)
    validation = ROOT / "data/qwen_sft/budget-v2/validation.jsonl"
    cmd = command(
        data / "prepared",
        validation,
        run / "model/adapter",
        ROOT / "runs" / ("qwen35-graph-node-" + a.name),
        ROOT / ".tools/models/Qwen3.5-4B",
    )
    dump(
        run / "node-sft-plan.json",
        {
            "status": "prepared_not_started",
            "command": cmd,
            "validation_sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
        },
    )
    assessment = summarize(run / "evaluation")
    state = {
        "status": "complete",
        "evaluation": str(run / "evaluation/assessment.json"),
        "router": str(run / "evaluation/router.json"),
        "router_config": str(run / "evaluation/router-config.json"),
        "node_manifest": str(data / "prepared/manifest.json"),
        "node_rows": manifest["rows"],
        "node_sft_plan": str(run / "node-sft-plan.json"),
        "node_sft_started": False,
        "router_updates": router.updates,
        "main_training_modified": False,
        "scope": "one external training game pilot, short local public-game diagnosis",
    }
    dump(ROOT / "data/state/graph_curriculum.json", state)
    print(
        json.dumps(
            {"state": state, "assessment": assessment}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
