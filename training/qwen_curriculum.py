"""Plan or explicitly run inverse -> native policy -> GGA GUI LoRA stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import ROOT
from .qwen_data import write_json
from .qwen_sft import main as run_sft
from .qwen_sft import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=ROOT / "data/qwen_sft/native-v2")
    parser.add_argument("--gui", type=Path, default=ROOT / "data/qwen_sft/miniwob-v1")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/qwen35-curriculum-v1"
    )
    parser.add_argument("--model-path", type=Path)
    parser.add_argument(
        "--recipe", type=Path, default=ROOT / "config/qwen35_gui_lora.json"
    )
    parser.add_argument(
        "--resume-first",
        type=Path,
        help="resume the first stage from a saved trainer checkpoint",
    )
    parser.add_argument("--skip-inverse", action="store_true")
    parser.add_argument(
        "--run", action="store_true", help="start the full GPU curriculum"
    )
    args = parser.parse_args(argv)
    if args.resume_first is not None:
        args.resume_first = args.resume_first.resolve()
        if not (args.resume_first / "trainer_state.json").is_file():
            raise ValueError("resume-first requires a saved trainer checkpoint")
    stages = ([] if args.skip_inverse else [("01-inverse", args.native, "inverse")]) + [
        ("02-native-policy", args.native, "policy"),
        ("03-gga-gui", args.gui, "policy"),
    ]
    plans = [
        prepare(
            data, args.output / name, args.recipe, stage, model_path=args.model_path
        )
        for name, data, stage in stages
    ]
    plan = {
        "training_started": False,
        "resume_first": str(args.resume_first) if args.resume_first else None,
        "stages": [{"name": stage[0], **item} for stage, item in zip(stages, plans)],
        "adapter_transfer": "Previous stage adapter weights initialize the next stage; optimizer resets.",
        "limits": "Offline warm-up. Graph routing RL and real game success evaluation remain separate.",
    }
    if not args.run:
        print(json.dumps(plan, indent=2))
        return
    if args.output.exists():
        raise FileExistsError(
            "use a fresh curriculum output; resume individual stages with training.qwen_sft"
        )
    args.output.mkdir(parents=True)
    write_json(args.output / "plan.json", plan)
    previous = None
    progress = {
        "status": "running",
        "completed": [],
        "resumed_from": str(args.resume_first) if args.resume_first else None,
    }
    write_json(args.output / "curriculum.json", progress)
    try:
        for index, (name, data, stage) in enumerate(stages):
            output = args.output / name
            options = [
                "--data",
                str(data),
                "--output",
                str(output),
                "--stage",
                stage,
                "--run",
            ]
            options += ["--recipe", str(args.recipe)]
            if args.model_path is not None:
                options += ["--model-path", str(args.model_path)]
            progress["active_stage"] = name
            write_json(args.output / "curriculum.json", progress)
            if index == 0 and args.resume_first is not None:
                options += ["--resume", str(args.resume_first)]
            elif previous is not None:
                options += ["--init-adapter", str(previous)]
            run_sft(options)
            checkpoints = [
                p.parent
                for p in output.rglob("adapter_model.safetensors")
                if (p.parent / "adapter_config.json").is_file()
            ]
            if not checkpoints:
                raise RuntimeError("stage completed without a saved LoRA adapter")
            previous = max(
                checkpoints,
                key=lambda p: (p / "adapter_model.safetensors").stat().st_mtime_ns,
            )
            progress["completed"].append({"stage": name, "adapter": str(previous)})
            write_json(args.output / "curriculum.json", progress)
        progress.update(
            status="complete", active_stage=None, final_adapter=str(previous)
        )
    except Exception as exc:
        progress.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        write_json(args.output / "curriculum.json", progress)


if __name__ == "__main__":
    main()
