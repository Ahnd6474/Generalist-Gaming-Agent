"""Visible-rule negative plans for critic/action training, explicitly synthetic."""

import ast
import copy
import json
import re

from .graph_teacher import KEYS, move


def _replace_upstream(row, bad, review=None):
    row = copy.deepcopy(row)
    lines = row["messages"][1]["content"].split("\n")
    for i, line in enumerate(lines):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("upstream"), dict):
            value["upstream"]["plan"] = bad
            if review is not None:
                value["upstream"]["review"] = review
            lines[i] = json.dumps(value, ensure_ascii=False)
    row["messages"][1]["content"] = "\n".join(lines)
    return row


def negative_plans(checked):
    groups = {}
    for role, row, meta in checked:
        key = (meta["episode"], meta["step"], meta["observation_sha256"])
        group = groups.setdefault(key, {})
        if (
            role in {"perceive", "review"}
            or role == "action"
            and meta.get("route") == "reviewed"
        ):
            group[role] = (row, meta)
    extra = []
    for group in groups.values():
        if not {"perceive", "review", "action"} <= group.keys():
            continue
        caption = json.loads(group["perceive"][0]["messages"][-1]["content"])["summary"]
        match = re.search(r"Visible 4x4 board rows: (\[\[.*\]\])\. Legal", caption)
        if not match:
            continue
        board = ast.literal_eval(match.group(1))
        bad_key = next((key for key in KEYS if not move(board, key)[2]), None)
        if bad_key is None:
            continue
        action = json.loads(group["action"][0]["messages"][-1]["content"])
        good_key = action.get("params", {}).get("key")
        if (
            action.get("tool") != "press_key"
            or good_key not in KEYS
            or not move(board, good_key)[2]
        ):
            raise ValueError("verified source action disagrees with board rules")
        bad = {"summary": f"Press {bad_key} once.", "uncertainty": 0.5}
        critique = {
            "summary": f"Reject the proposed {bad_key}: it leaves the visible tiles unchanged. Press {good_key} instead, a legal move. Longer-term optimality is unverified.",
            "uncertainty": 0.5,
        }
        critic_row = _replace_upstream(group["review"][0], bad)
        critic_row["messages"][-1]["content"] = json.dumps(critique)
        action_row = _replace_upstream(group["action"][0], bad, critique)
        for role, row in [("review", critic_row), ("action", action_row)]:
            meta = {
                **group[role][1],
                "annotation_type": "synthetic_invalid_plan",
                "invalid_plan_key": bad_key,
                "corrected_action_key": good_key,
                "invalid_plan_executed": False,
                "actor_target_execution_verified": True,
            }
            extra.append((role, row, meta))
    return extra
