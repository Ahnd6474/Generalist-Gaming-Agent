"""Offline input discovery, safe ZIP import, public-tool replay and coverage."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import random
import shutil
import stat
import zipfile
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace


@cache
def trainer():
    spec = importlib.util.spec_from_file_location(
        "gga_offline_train", Path(__file__).with_name("train_multigame.py")
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


EXPECTED_GAMES = [
    "general_pong_v1",
    "general_breakout_v1",
    "general_invaders_v1",
    "general_gravity_v1",
    "general_maze_v1",
    "general_laser_v1",
    "general_memory_v1",
    "general_target_v1",
    "general_dive_v1",
    "general_tower_v2",
    "external_2048_v2",
    "general_mines_v1",
    "off_line",
    "asteroid_capitalist",
    "blarglike",
]
HOST_TOOLS = {
    "vision",
    "effect",
    "input_program",
    "wait_change",
    "notes",
    "object_action",
    "track_paddle",
    "navigate_maze",
    "hold_pointer",
    "release_inputs",
}


def find_data(root):
    root = Path(root)
    found = []
    for p in root.rglob("manifest.json"):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if (
            m.get("schema") in {"gga-rendered-sft-v1", "gga-rendered-sft-v2"}
            and (p.parent / "train.jsonl").is_file()
        ):
            found.append(p.parent.resolve())
    return sorted(set(found))


def unpack(archive, cache, max_bytes=8 * 1024**3):
    archive = Path(archive).resolve()
    t = trainer()
    target = Path(cache).resolve() / t.sha(archive)
    if (target / "unpacked.complete").exists():
        return target
    if target.exists():
        raise FileExistsError("partial extraction retained: " + str(target))
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        if len(entries) > 200000 or sum(x.file_size for x in entries) > max_bytes:
            raise ValueError("ZIP exceeds configured extraction budget")
        used = set()
        for entry in entries:
            name = entry.filename.replace("\\", "/")
            path = (target / name).resolve()
            if (
                not path.is_relative_to(target)
                or ":" in name
                or stat.S_ISLNK(entry.external_attr >> 16)
                or path.as_posix().casefold() in used
            ):
                raise ValueError("unsafe or duplicate ZIP member: " + name)
            used.add(path.as_posix().casefold())
        target.mkdir(parents=True)
        for entry in entries:
            path = target / entry.filename.replace("\\", "/")
            if entry.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    (target / "unpacked.complete").write_text("complete\n")
    return target


def input_roots(paths, cache):
    roots = []
    for value in paths:
        p = Path(value)
        if p.is_file() and p.suffix.lower() == ".zip":
            p = unpack(p, cache)
        if not p.is_dir():
            raise FileNotFoundError(p)
        roots.extend(find_data(p))
    if not roots:
        raise FileNotFoundError(
            "no rendered SFT manifest found; point DATA_INPUTS at the uploaded bundle folder or ZIP"
        )
    return sorted(set(roots))


def observation(row, root):
    from agent_runtime import payloads

    v, pictures, _ = payloads(row['messages'])
    pictures=[p for p in pictures if p.get('type')=='image']
    if not pictures or not isinstance(v.get('game'),dict):
        raise ValueError("public screenshot required")
    image=trainer().inside(root,pictures[-1]['path']).read_bytes()
    return SimpleNamespace(
        image=image,
        info=copy.deepcopy(v["game"]),
        elapsed_s=v.get("elapsed_s", 0.2),
        frame=v.get("frame", 4),
        held=v.get("held", {}),
        program=v.get("program", []),
        program_left_s=v.get("program_left_s", 0),
        last_action=v.get("last_action", {}),
        history=[],
        frames=[],
    )


def with_context(row, task, result=None, tool=None, memory=None):
    value = copy.deepcopy(row)
    value["role"] = "main"
    for message in value["messages"]:
        if not isinstance(message["content"], list):
            continue
        for part in message["content"]:
            if part["type"] != "text":
                continue
            try:
                v = json.loads(part["text"])
            except ValueError:
                continue
            if not isinstance(v, dict):
                continue
            if v.get("active_agent") == "main":
                v.update(
                    task=task,
                    task_context={
                        "exercise": "public tool interface rehearsal; not a native gameplay success"
                    },
                    returned_results=[],
                )
                if result is not None:
                    v["returned_results"] = [
                        {
                            "agent": "host_tool",
                            "tool": tool,
                            "result": result,
                            "host_generated": True,
                        }
                    ]
            if "memory" in v:
                v["memory"] = memory or ""
            if "public_tool_state" in v:
                v["public_tool_state"]["already_inspected_this_observation"] = (
                    tool == "vision"
                )
            part["text"] = json.dumps(v, separators=(",", ":"))
    return value


def continue_after_tool(row, result, tool, memory=None):
    """Replay a verified source operation after a real read on the same pixels.

    This is not a claim that an after-query native trajectory was recorded.
    Preserve the source task/inbox; querying does not create a new skip label.
    """
    if row.get('native_event_verified') is not True or row.get('role') != 'main':
        raise ValueError('continuation needs a verified main source operation')
    value = copy.deepcopy(row)
    changed = False
    for message in value['messages']:
        if message.get('role')!='user':
            continue
        string_content=isinstance(message['content'],str)
        for part in ([{'type':'text','text':message['content']}] if string_content else message['content']):
            if part.get('type') != 'text':
                continue
            lines=[]
            for line in part['text'].splitlines(keepends=True):
                try: state=json.loads(line)
                except ValueError:
                    lines.append(line);continue
                if not isinstance(state,dict):
                    lines.append(line);continue
                if state.get('active_agent')=='main':
                    state.setdefault('returned_results', []).append({'agent':'host_tool', 'tool':tool,
                        'result':copy.deepcopy(result), 'host_generated':True})
                    state['task'] = state.get('task', '') + '\nUse the supplied public tool result and continue the original game task. A completed query is not a reason to wait.'
                    if memory is not None:
                        state['task'] += ' Preserve the supplied observed fact in short memory while choosing the next operation.'
                    state.setdefault('public_tool_state', {})['already_inspected_this_observation'] = tool == 'vision'
                    changed=True
                if 'public_tool_state' in state:
                    state['public_tool_state']['already_inspected_this_observation']=tool=='vision'
                lines.append(json.dumps(state,ensure_ascii=False,separators=(',',':'))+('\n' if line.endswith('\n') else ''))
            part['text']=''.join(lines)
            if string_content:
                message['content']=part['text']
    if not changed:
        raise ValueError('verified source has no current main observation')
    if memory is not None:
        value['target']['memory'] = memory
    value.update(kind='public_tool_continuation:' + tool, native_event_verified=False,
        supervision={'kind':'public_tool_replay', 'tool_call_verified':True,
            'source_native_event_verified':True, 'native_game_success_claimed':False,
            'native_after_query_verified':False, 'continuation_basis':'same_observation_verified_source_operation',
            'tool':tool, 'source_row':row['id']})
    value['id'] = hashlib.sha256(json.dumps([value['messages'],value['target']], sort_keys=True).encode()).hexdigest()
    return value


def augment(rows, root, per_game=6):
    """Execute existing public tools on stored screenshots, never a hidden game."""
    from gga.protocol import Action

    from submission.grounded_tools import GroundedToolbox
    from submission.public_tools import documented_key

    groups = defaultdict(list)
    for row in rows:
        if row["role"] == "main" and row.get("native_event_verified") is True:
            groups[row["game"]].append(row)
    added = []
    audit = Counter()

    def emit(row, task, target, tool, *, result=None, previous_tool=None, note=None):
        value = with_context(row, task, result, previous_tool, note)
        value.update(
            target=target,
            kind="public_tool_replay:" + tool,
            native_event_verified=False,
            supervision={
                "kind": "public_tool_replay",
                "tool_call_verified": True,
                "source_native_event_verified": True,
                "native_game_success_claimed": False,
                "tool": tool,
                "source_row": row["id"],
            },
        )
        value["id"] = hashlib.sha256(
            json.dumps([value["messages"], target], sort_keys=True).encode()
        ).hexdigest()
        added.append(value)
        audit[tool] += 1

    def call(row, obs, name, args, task, box=None, result=None, previous_tool=None):
        box = box or GroundedToolbox()
        box.observe(obs)
        answer, action = box.call(name, args, obs)
        emit(
            row,
            task,
            {"op": "tool", "name": name, "args": args},
            name,
            result=result,
            previous_tool=previous_tool,
        )
        return box, answer, action

    def continuation(row, result, tool, memory=None):
        added.append(continue_after_tool(row, result, tool, memory))
        audit[tool] += 1

    for game, pool in sorted(groups.items()):
        pool = sorted(pool, key=lambda r: r["id"])
        random.Random("offline-tool-replay:" + game).shuffle(pool)
        for row in pool[:per_game]:
            obs = observation(row, root)
            box = GroundedToolbox()
            box.observe(obs)
            schemas = box.schemas(obs)
            # Rehearsals have explicit task context, so these labels do not claim
            # that repeatedly looking or waiting improves the game's score.
            _, visible, _ = call(
                row,
                obs,
                "vision",
                {},
                "Inspect the currently visible objects once for a requested scene check.",
                box,
            )
            projection = {**visible, "objects": visible.get("objects", [])[:4]}
            selectable = [o for o in projection["objects"] if o.get("selectable", True)]
            if selectable:
                obj = max(selectable, key=lambda o: (o["center"][0], -o["center"][1]))
                call(
                    row,
                    obs,
                    "object_action",
                    {"object_id": obj["id"], "mode": "move"},
                    "Move the pointer to the selectable object with the greatest center x in this returned list; break ties by smallest y. Do not click it.",
                    box,
                    projection,
                    "vision",
                )
            # Verify actual error results, then teach one recovery rather than
            # an infinite repeated lookup on the same frame.
            bad = GroundedToolbox()
            bad.observe(obs)
            missing, _ = bad.call(
                "object_action", {"object_id": "not-a-visible-id", "mode": "click"}, obs
            )
            call(
                row,
                obs,
                "vision",
                {},
                "The requested object ID was not visible. Inspect once to obtain current IDs before choosing a target.",
                bad,
                missing,
                "object_action",
            )
            duplicate, _ = bad.call("vision", {}, obs)
            continuation(row, duplicate, 'vision')
            note = "Observed controls: " + obs.info.get("controls", "")[:100]
            notes, stored, _ = call(
                row,
                obs,
                "notes",
                {"key": "controls", "value": note},
                "Store the observed control description as an unverified note for this task.",
            )
            call(
                row,
                obs,
                "notes",
                {"key": "controls"},
                "Retrieve the controls note saved in this shared scratchpad.",
                notes,
                stored,
                "notes",
            )
            read, _ = notes.call("notes", {"key": "controls"}, obs)
            continuation(row, read, 'notes', read['value'])
            call(
                row,
                obs,
                "wait_change",
                {"timeout_ms": 300},
                "Wait once for visible change with a bounded300ms timeout; do not assume the game is complete.",
            )
            if obs.held.get("keys") or obs.held.get("buttons"):
                call(
                    row,
                    obs,
                    "release_inputs",
                    {},
                    "Stop all currently held input now for an explicitly requested control interruption.",
                )
            # Explicit control rehearsal only; not a fabricated optimal move.
            key = next(
                (
                    k
                    for k in [
                        "ArrowUp",
                        "ArrowDown",
                        "ArrowLeft",
                        "ArrowRight",
                        "w",
                        "a",
                        "s",
                        "d",
                    ]
                    if documented_key(k, obs.info.get("controls", ""))
                ),
                None,
            )
            if key:
                call(
                    row,
                    obs,
                    "input_program",
                    {"keys": [key], "buttons": [], "duration_ms": 200},
                    "For this control rehearsal, issue the publicly documented "
                    + key
                    + " input for200ms using a bounded program.",
                )
            if "track_paddle" in schemas:
                call(
                    row,
                    obs,
                    "track_paddle",
                    {"duration_ms": 3000},
                    "Use the visible paddle and ball for a bounded3s tracking lease. Do not infer a start or serve key.",
                )
            if "navigate_maze" in schemas:
                call(
                    row,
                    obs,
                    "navigate_maze",
                    {"max_cells": 8},
                    "Request a bounded public-pixel route through this visible maze, at most8 cells.",
                )
            # Pixel change can be measured across stored normal observations.
            # This is never labelled as causal reward or successful progress.
            earlier = next(
                (
                    r
                    for r in pool
                    if r.get("seed") == row.get("seed")
                    and r["target"].get("op") == "act"
                    and r["target"].get("tool") != "skip"
                    and r["id"] != row["id"]
                    and observation(r, root).frame < obs.frame
                ),
                None,
            )
            if earlier is not None:
                prior = observation(earlier, root)
                effect = GroundedToolbox()
                effect.observe(prior)
                prior_action = earlier["target"]
                effect.record_action(
                    Action(prior_action["tool"], prior_action["params"], {}), prior
                )
                # The action comes from a verified source. Comparing these two
                # stored frames still establishes neither causality nor success.
                effect.observe(obs)
                measured, _ = effect.call("effect", {}, obs)
                measured = {k: v for k, v in measured.items() if k != "local_change"}
                emit(
                    row,
                    "Measure screen pixel change since the stored public baseline frame "
                    + str(prior.frame)
                    + ". No action causality or game success is established.",
                    {"op": "tool", "name": "effect", "args": {}},
                    "effect",
                )
                continuation(row, measured, 'effect', 'Screen change=' + str(measured.get('screen_change')) + '; success unknown.')
    return added, dict(audit)


def prepare(paths, out, *, cache, add_replays=True, per_game=6, require_all=False):
    t = trainer()
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError("use a new preparation directory: " + str(out))
    (out / "images").mkdir(parents=True)
    rows, sources, seen = [], [], set()
    for root in input_roots(paths, cache):
        values, digest = t.load_data(root)
        sources.append(
            {"manifest_sha256": digest, "source": str(root), "rows": len(values)}
        )
        for original in values:
            if original["game"] == "cavebots":
                continue  # Preserve the declared held-out game.
            row = copy.deepcopy(original)
            for message in row["messages"]:
                if isinstance(message["content"], list):
                    for part in message["content"]:
                        if part["type"] == "image":
                            src = t.inside(root, part["path"])
                            name = "images/" + t.sha(src) + ".image"
                            if not (out / name).exists():
                                shutil.copyfile(src, out / name)
                            part["path"] = name
            ident = hashlib.sha256(
                json.dumps([row["messages"], row["target"]], sort_keys=True).encode()
            ).hexdigest()
            if ident not in seen:
                row["id"] = ident
                seen.add(ident)
                rows.append(row)
    native_count = sum(r.get("native_event_verified") is True for r in rows)
    replay_audit = {}
    if add_replays:
        added, replay_audit = augment(rows, out, per_game)
        for row in added:
            if row["id"] not in seen:
                rows.append(row)
                seen.add(row["id"])
    rows.sort(key=lambda r: r["id"])
    games = Counter(r["game"] for r in rows)
    tools = Counter(
        r["target"].get("name", r["target"].get("tool"))
        for r in rows
        if r["target"].get("op") in {"act", "tool"}
    )
    coverage = {
        "rows": len(rows),
        "native_rows": native_count,
        "public_tool_replay_rows": sum(
            r.get("supervision", {}).get("kind") == "public_tool_replay" for r in rows
        ),
        "games": dict(games),
        "roles": dict(Counter(r["role"] for r in rows)),
        "operations": dict(Counter(r["target"]["op"] for r in rows)),
        "tools": dict(tools),
        "expected_train_games": EXPECTED_GAMES,
        "missing_games": sorted(set(EXPECTED_GAMES) - games.keys()),
        "missing_host_tools": sorted(HOST_TOOLS - tools.keys()),
        "heldout_excluded": ["cavebots"],
        "tool_replays_are_native_successes": False,
        "replay_audit": replay_audit,
    }
    if require_all and coverage["missing_games"]:
        raise ValueError(
            "missing game demonstrations: " + str(coverage["missing_games"])
        )
    (out / "train.jsonl").write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )
    t.write_json(out / "coverage.json", coverage)
    manifest = {
        "schema": "gga-rendered-sft-v2",
        "rows": len(rows),
        "games": dict(games),
        "sources": sources,
        "files_sha256": {
            p.relative_to(out).as_posix(): t.sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    t.write_json(out / "manifest.json", manifest)
    t.load_data(out)
    return coverage
