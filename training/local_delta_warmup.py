"""Verified success CE warmup, kept outside the on-policy PPO estimator."""

import hashlib
import json

from . import ROOT
from .graph_workflow import dump


def verify(config):
    root = (ROOT / config["data"]).resolve()
    if not root.is_relative_to(ROOT):
        raise ValueError("correction data outside project")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["selected_rows"] < 64:
        raise ValueError("correction data not ready")
    for name, digest in manifest["files_sha256"].items():
        path = (root / name).resolve()
        if (
            not path.is_relative_to(root)
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("correction data pin differs: " + name)
    return root, manifest


def request_for(root, row):
    from gga.protocol import tools

    from scripts.eval_delegation_prompt import reconstruct
    from submission.llm_interface import LLMConfig

    from .grounded_tool_agent import GroundedToolAgent
    from .tool_sft_data import scene

    if row["role"] not in {"main", "skill"}:
        return reconstruct(root, row)
    obs, state = scene(root, row)
    agent = GroundedToolAgent(object(), LLMConfig(model="Qwen/Qwen3.5-4B"))
    agent._reset()
    agent._begin_step(obs)
    agent.toolbox.observe(obs)
    active = {}
    for line in row["messages"][1]["content"].splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("active_agent") == row["role"]:
            active = value
    if row["role"] != "main":
        agent.stack.append(
            agent._frame(
                row["role"], active.get("task", ""), active.get("task_context", {})
            )
        )
    frame = agent.stack[-1]
    frame.task = active.get("task", frame.task)
    frame.context = active.get("task_context", frame.context)
    frame.memory = state.get("memory", "")
    frame.inbox = active.get("returned_results", [])
    agent.recent.extend(state.get("recent_requests_not_confirmed_execution", []))
    return agent.build_agent_request(
        obs, tools(obs.info["width"], obs.info["height"]), frame, 0
    )


def run(policy, ctx, config, run_config, update, out):
    from .joint_policy import Sample

    root, manifest = verify(config)
    rows = [
        json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()
    ]
    if len(rows) != manifest["selected_rows"]:
        raise ValueError("correction row count differs")
    samples = []
    eos = policy.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    for index, row in enumerate(rows):
        if index % ctx.world_size != ctx.rank:
            continue
        request = request_for(root, row)
        inputs = {k: v.detach().cpu() for k, v in policy.encode(request).items()}
        ids = policy.processor.tokenizer.encode(
            json.dumps(row["target"], ensure_ascii=False, separators=(",", ":")),
            add_special_tokens=False,
        ) + [eos]
        if len(ids) > 128:
            raise ValueError("correction exceeds response budget")
        samples.append(
            Sample(
                "success-" + str(index),
                policy.version,
                row["role"],
                inputs,
                policy.torch.tensor(ids),
                None,
            )
        )
    total_tokens = sum(ctx.gather(sum(s.tokens.numel() for s in samples)))
    reports = []
    for epoch in range(config.get("epochs", 2)):
        for sample in samples:
            sample.version = policy.version
        report = update(
            policy,
            samples,
            [None] * len(samples),
            ctx,
            lr=config["lr"],
            cfg=run_config["kl"],
            ppo=run_config["ppo"],
            objective="supervised",
            teacher_mask=[True] * len(samples),
            sample_weights=[1 / total_tokens] * len(samples),
        )
        reports.append(report)
        policy.reference.verify()
        policy.verify_grounding()
        if ctx.rank == 0:
            dump(
                out / "success-warmup.json",
                {
                    "status": "running",
                    "reports": reports,
                    "manifest": str(root / "manifest.json"),
                    "rows": len(rows),
                    "unique_output_tokens": total_tokens,
                    "on_policy_ppo_samples": False,
                },
            )
    if ctx.rank == 0:
        dump(
            out / "success-warmup.json",
            {
                "status": "complete",
                "reports": reports,
                "manifest": str(root / "manifest.json"),
                "rows": len(rows),
                "unique_output_tokens": total_tokens,
                "on_policy_ppo_samples": False,
            },
        )
    policy.samples.clear()
    policy.calls = []
    return reports
