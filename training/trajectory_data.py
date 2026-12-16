"""Loss-preserving native multi-turn chunks with explicit episode/task boundaries."""

from __future__ import annotations

import json


def context_of(row):
    text = row["messages"][1]["content"]
    return json.loads(text[text.index("{") :])


def join_chunk(items):
    """items are (canonical row, original provenance); inputs are already guarded."""
    rows = [x[0] for x in items]
    proofs = [x[1] for x in items]
    if len(rows) == 1:
        return rows[0], dict(
            proofs[0], action_targets=1, chunk_steps=[proofs[0].get("step")]
        )
    contexts = [context_of(x) for x in rows]
    common = {
        k: v
        for k, v in contexts[0].items()
        if all(c.get(k) == v and k in c for c in contexts[1:])
    }
    system = rows[0]["messages"][0]["content"]
    system += (
        "\nThis conversation follows consecutive steps in one source episode/chunk. Shared context: "
        + json.dumps(common, ensure_ascii=False)
    )
    messages = [{"role": "system", "content": system}]
    images = []
    for row, context in zip(rows, contexts):
        dynamic = {k: v for k, v in context.items() if k not in common}
        messages.append(
            {
                "role": "user",
                "content": "<image>\n" * len(row["images"])
                + json.dumps(dynamic, ensure_ascii=False)
                .replace("<", "\\u003c")
                .replace(">", "\\u003e"),
            }
        )
        messages.append(row["messages"][-1].copy())
        images.extend(row["images"])
    proof = dict(
        proofs[0],
        action_targets=len(rows),
        chunk_steps=[p["step"] for p in proofs],
        source_rows=[p["source_row"] for p in proofs],
    )
    return {"messages": messages, "images": images}, proof


def chunks(items, max_steps=8):
    """Never cross source/episode/stage, nonconsecutive time, or unknown time."""
    pending = []
    last = None
    for row, proof in items:
        key = (
            proof["source_path"],
            proof["episode"],
            proof["stage"],
            proof.get("domain"),
        )
        step = proof.get("step")
        contiguous = (
            last is not None
            and key == last[0]
            and isinstance(step, int)
            and isinstance(last[1], int)
            and step == last[1] + 1
        )
        if pending and (not contiguous or len(pending) >= max_steps):
            yield join_chunk(pending)
            pending = []
        pending.append((row, proof))
        last = (key, step)
    if pending:
        yield join_chunk(pending)


def unfold_chunk(row):
    """Independent-query view of the exact same observations and action targets."""
    marker = "\nThis conversation follows consecutive steps in one source episode/chunk. Shared context: "
    system = row["messages"][0]["content"]
    if marker not in system:
        yield row
        return
    original, _, shared_text = system.partition(marker)
    shared = json.loads(shared_text)
    offset = 0
    for user, assistant in zip(row["messages"][1::2], row["messages"][2::2]):
        count = user["content"].count("<image>")
        dynamic = context_of({"messages": [{}, user]})
        context = {**shared, **dynamic}
        yield {
            "messages": [
                {"role": "system", "content": original},
                {
                    "role": "user",
                    "content": "<image>\n" * count
                    + json.dumps(context, ensure_ascii=False)
                    .replace("<", "\\u003c")
                    .replace(">", "\\u003e"),
                },
                assistant.copy(),
            ],
            "images": row["images"][offset : offset + count],
        }
        offset += count
    if offset != len(row["images"]):
        raise ValueError("Chunk image alignment changed")
