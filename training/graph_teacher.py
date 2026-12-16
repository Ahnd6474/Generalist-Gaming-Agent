"""A weak, deterministic 2048 recovery teacher, verified by executed transitions.

Reads only rendered tile text in the TRAIN environment. Student inputs are
screenshots, never this DOM board or the private score reader. This is a local
heuristic, not an expert or a guarantee of long-horizon improvement.
"""

KEYS = ("ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft")

BOARD_JS = """() => {
 const board=Array.from({length:4},()=>[0,0,0,0]);
 for(const el of document.querySelectorAll('.tile-container>.tile')){
  const p=el.className.match(/tile-position-(\\d)-(\\d)/);
  const inner=el.querySelector('.tile-inner');
  if(p&&inner)board[Number(p[2])-1][Number(p[1])-1]=Math.max(
   board[Number(p[2])-1][Number(p[1])-1],Number(inner.textContent));
 }
 return board;
}"""


def move(board, key):
    if key not in KEYS or len(board) != 4 or any(len(r) != 4 for r in board):
        raise ValueError("invalid board or key")
    out = [list(r) for r in board]
    gain = 0
    vertical = key in ("ArrowUp", "ArrowDown")
    reverse = key in ("ArrowRight", "ArrowDown")
    for i in range(4):
        line = [board[j][i] if vertical else board[i][j] for j in range(4)]
        if reverse:
            line.reverse()
        vals = [v for v in line if v]
        merged = []
        j = 0
        while j < len(vals):
            if j + 1 < len(vals) and vals[j] == vals[j + 1]:
                merged.append(2 * vals[j])
                gain += 2 * vals[j]
                j += 2
            else:
                merged.append(vals[j])
                j += 1
        merged += [0] * (4 - len(merged))
        if reverse:
            merged.reverse()
        for j, v in enumerate(merged):
            if vertical:
                out[j][i] = v
            else:
                out[i][j] = v
    return out, gain, out != board


def propose(board):
    candidates = []
    for key in KEYS:
        after, gain, moved = move(board, key)
        if moved:
            empty = sum(v == 0 for row in after for v in row)
            # Modest immediate-gain/space heuristic; no hidden game state.
            candidates.append((gain + 2 * empty, gain, key, after))
    if not candidates:
        return None
    _, gain, key, after = max(candidates, key=lambda c: (c[0], c[1], -KEYS.index(c[2])))
    return {"tool": "press_key", "params": {"key": key}}, after, gain


def verified_spawn(predicted, actual):
    if (
        len(predicted) != 4
        or len(actual) != 4
        or any(len(r) != 4 for r in [*predicted, *actual])
    ):
        return False
    diff = [
        (a, b) for ra, rb in zip(predicted, actual) for a, b in zip(ra, rb) if a != b
    ]
    return len(diff) == 1 and diff[0][0] == 0 and diff[0][1] in (2, 4)


def labels(board, action, gain, failure):
    legal = [key for key in KEYS if move(board, key)[2]]
    state = {
        "summary": f"Visible 4x4 board rows: {board}. Legal slide keys: {legal}.",
        "uncertainty": 0.5,
    }
    plan = {
        "summary": f"Press {action['params']['key']} once. It is a legal slide with immediate merge gain {gain}; reassess the next screenshot.",
        "uncertainty": 0.5,
    }
    review = {
        "summary": f"Previous observation/action issue: {failure or 'none recorded'}. The proposed key is legal on the current visible board. Longer-term optimality is unverified.",
        "uncertainty": 0.5,
    }
    return {
        "perceive": state,
        "plan": plan,
        "review": review,
        "action": {"tool": action["tool"], "params": action["params"]},
    }
