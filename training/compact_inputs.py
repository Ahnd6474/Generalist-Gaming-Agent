"""Lossless MiniGrid cell legend and causally invariant native chunk context."""

from __future__ import annotations

import json

from .trajectory_data import context_of, unfold_chunk

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!?"
INITIAL_KEYS = {
    "game",
    "objective",
    "action_space",
    "task_type",
    "image_order",
    "encoding",
    "grid_shape",
    "goal",
    "grid_codec",
}
MARKER = "\nInitial episode context (later user messages may override these fields): "


def compact_context(context):
    context = dict(context)
    flat = context.pop("symbolic_grid_flat", None)
    if flat is not None:
        if len(flat) != 147:
            raise ValueError("Expected exact 7x7x3 MiniGrid observation")
        cells = [tuple(flat[i : i + 3]) for i in range(0, 147, 3)]
        unique = sorted(set(cells))
        legend = {ALPHABET[i]: list(cell) for i, cell in enumerate(unique)}
        inverse = {tuple(v): k for k, v in legend.items()}
        codes = "".join(inverse[c] for c in cells)
        context["grid_cell_legend"] = legend
        context["grid_cell_codes"] = [codes[i : i + 7] for i in range(0, 49, 7)]
        context["grid_codec"] = (
            "minigrid-cell-legend-v1; preserve original first-axis/second-axis order; legend is exact object,color,state"
        )
        if expand_context(context)["symbolic_grid_flat"] != list(flat):
            raise ValueError("Grid codec is not lossless")
    return context


def expand_context(context):
    context = dict(context)
    if "grid_cell_codes" in context:
        legend = context.pop("grid_cell_legend")
        codes = "".join(context.pop("grid_cell_codes"))
        if len(codes) != 49:
            raise ValueError("Invalid cell code count")
        context["symbolic_grid_flat"] = [v for c in codes for v in legend[c]]
        context.pop("grid_codec", None)
    return context


def dumps(value):
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def pack_native(rows):
    """Initial prefix uses only the first observation, never future invariants."""
    if not rows:
        raise ValueError("Empty native trajectory")
    contexts = [compact_context(context_of(r)) for r in rows]
    initial = {k: v for k, v in contexts[0].items() if k in INITIAL_KEYS}
    original = rows[0]["messages"][0]["content"]
    messages = [{"role": "system", "content": original + MARKER + dumps(initial)}]
    images = []
    for row, context in zip(rows, contexts):
        dynamic = {
            k: v for k, v in context.items() if k not in initial or initial[k] != v
        }
        messages.extend(
            [
                {
                    "role": "user",
                    "content": "<image>\n" * len(row["images"]) + dumps(dynamic),
                },
                row["messages"][-1].copy(),
            ]
        )
        images.extend(row["images"])
    return {"messages": messages, "images": images}


def repack(row):
    return pack_native(list(unfold_chunk(row)))


def unpack_native(row):
    original, separator, value = row["messages"][0]["content"].partition(MARKER)
    if not separator:
        yield row
        return
    initial = json.loads(value)
    offset = 0
    for user, answer in zip(row["messages"][1::2], row["messages"][2::2]):
        context = expand_context({**initial, **context_of({"messages": [{}, user]})})
        n = user["content"].count("<image>")
        yield {
            "messages": [
                {"role": "system", "content": original},
                {"role": "user", "content": "<image>\n" * n + dumps(context)},
                answer.copy(),
            ],
            "images": row["images"][offset : offset + n],
        }
        offset += n
    if offset != len(row["images"]):
        raise ValueError("Misaligned images")
