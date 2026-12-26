"""Small public-pixel teachers for new curriculum games, with abstention.

These are collection teachers, not learned agents or general-purpose detectors.
Fixed 800x900 board geometry is manually calibrated from rendered screenshots.
Every board read is checked; no native reader, DOM, rewards or game state enter
the action selector. Native outcomes may subsequently accept/reject trajectories.
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import io
import json
import random
import re

import numpy as np
from PIL import Image


class UncertainPixels(BaseException):
    """Escape the runtime fallback handler; uncertainty must not become a label."""


class WaitForPixels(BaseException):
    """A collector-side wait is not a model-selected skip training target."""


def tool(tool_name, **args):
    return {"op": "tool", "name": tool_name, "args": args}


def arithmetic(text):
    """Evaluate only short, bounded arithmetic, never code from a game/OCR."""
    text = text.replace("×", "*").replace("x", "*").replace("÷", "/").replace("−", "-")
    text = text.split("=")[0].strip()
    if len(text) > 64 or not re.fullmatch(r"[\d\s+*/().-]+", text):
        raise ValueError("unreadable equation")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 10000:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * visit(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): result = a + b
            elif isinstance(node.op, ast.Sub): result = a - b
            elif isinstance(node.op, ast.Mult): result = a * b
            else: result = a / b
            if abs(result) <= 100000:
                return result
        raise ValueError("unsupported equation")
    return visit(ast.parse(text, mode="eval").body)


def lights_solution(board, diagonals=False):
    """GF(2) solution; count/order is not used as a hidden reward signal."""
    n = len(board)
    a = np.zeros((n*n, n*n+1), dtype=np.uint8)
    neighbors = [(0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)] if diagonals else [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
    for y in range(n):
        for x in range(n):
            a[y*n+x, -1] = bool(board[y][x])
            for dy, dx in neighbors:
                yy, xx = y+dy, x+dx
                if 0 <= yy < n and 0 <= xx < n:
                    a[yy*n+xx, y*n+x] = 1
    pivots = []
    r = 0
    for c in range(n*n):
        candidates = np.flatnonzero(a[r:, c])
        if not len(candidates):
            continue
        k = r + candidates[0]
        a[[r, k]] = a[[k, r]]
        for rr in range(n*n):
            if rr != r and a[rr, c]:
                a[rr] ^= a[r]
        pivots.append(c)
        r += 1
    if any(not row[:-1].any() and row[-1] for row in a):
        raise UncertainPixels("inconsistent visible lights board")
    solution = np.zeros(n*n, dtype=np.uint8)
    for i, c in enumerate(pivots):
        solution[c] = a[i, -1]
    return [(int(i)//n, int(i)%n) for i in np.flatnonzero(solution)]


WIN_LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]


def ttt_value(board, player):
    for line in WIN_LINES:
        values = [board[i] for i in line]
        if values == ["X"]*3: return 1
        if values == ["O"]*3: return -1
    if all(board): return 0
    outcomes = []
    for i, value in enumerate(board):
        if not value:
            child = list(board)
            child[i] = player
            outcomes.append(ttt_value(child, "O" if player == "X" else "X"))
    return (max if player == "X" else min)(outcomes)


class PixelTeacher:
    def __init__(self, game, seed, ocr, *, max_inputs=12):
        self.game, self.seed, self.ocr = game, seed, ocr
        self.rng = random.Random(seed)
        self.records = []
        self.inputs = 0
        self.stage = 0
        self.step = 0
        self.max_inputs = max_inputs
        self.last_equation = None
        self.board_y = None

    def select(self, state, raw):
        if state["game"]["width"] != 800 or state["game"]["height"] != 900:
            raise UncertainPixels("teacher supports only its visually calibrated viewport")
        image = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.int16)
        if self.stage == 0:
            self.stage += 1
            return "observe", tool("scene_snapshot", name="initial", include_texts=True), {}
        if "math_sprint" in self.game:
            return self.math(state, raw)
        if "lights_out" in self.game:
            if self.board_y is None:
                labels = self.ocr(raw)
                anchor = next((x for x in labels if x["text"].startswith("Moves:")), None)
                if not anchor: raise UncertainPixels("lights board anchor unreadable")
                self.board_y = round(anchor["box"][3])+72
            board = []
            for y in range(5):
                row = []
                for x in range(5):
                    xx, yy = 252+x*74, self.board_y+y*74
                    rgb = np.median(image[yy-8:yy+8, xx-8:xx+8], axis=(0,1))
                    if rgb[0] > 200 and rgb[1] > 160 and rgb[2] < 180: row.append(1)
                    elif min(rgb) > 190 and max(rgb)-min(rgb) < 40: row.append(0)
                    else: raise UncertainPixels("ambiguous light cell")
                board.append(row)
            solution = lights_solution(board)
            if not solution: raise UncertainPixels("visible lights already solved")
            y, x = self.rng.choice(solution)
            self.inputs += 1
            return "solve_lights", tool("click", x=252+x*74, y=self.board_y+y*74), {"visible_board": board, "rule": "classic orthogonal"}
        if "tic_tac_toe" in self.game:
            if self.board_y is None:
                labels = self.ocr(raw)
                turn = next((x for x in labels if "Your turn" in x["text"]), None)
                if not turn:
                    raise WaitForPixels("public turn label not yet visible")
                self.board_y = round(turn["box"][3])+81
            board = []
            for y in range(3):
                for x in range(3):
                    xx, yy = 276+x*124, self.board_y+y*124
                    patch = image[yy-38:yy+38, xx-38:xx+38]
                    red, green, blue = patch[:,:,0], patch[:,:,1], patch[:,:,2]
                    is_x = ((green-red > 35) & (blue-red > 15)).sum() > 45
                    is_o = ((red-green > 35) & (blue-green > 20)).sum() > 45
                    if is_x and is_o: raise UncertainPixels("ambiguous board glyph")
                    board.append("X" if is_x else "O" if is_o else "")
            if board.count("X") != board.count("O"):
                raise WaitForPixels("opponent animation has not settled")
            choices = []
            for i, value in enumerate(board):
                if not value:
                    child = list(board); child[i] = "X"
                    choices.append((ttt_value(child, "O"), i))
            if not choices: raise UncertainPixels("full board")
            best = max(v for v, _ in choices)
            i = self.rng.choice([i for v, i in choices if v == best])
            self.inputs += 1
            return "board_move", tool("click", x=276+(i%3)*124, y=self.board_y+(i//3)*124), {"visible_board": board}
        if "cookie_clicker" in self.game:
            if self.inputs >= self.max_inputs: raise UncertainPixels("bounded incremental demonstration complete")
            # Unique large brown circular foreground component, not a DOM selector.
            red, green, blue = image[:,:,0], image[:,:,1], image[:,:,2]
            mask = (red > green+20) & (green > blue+20) & (red > 100)
            mask[:330] = False; mask[680:] = False; mask[:,380:] = False
            ys, xs = np.where(mask)
            if len(xs) < 10000: raise UncertainPixels("large cookie not visible")
            x, y = round(float(np.median(xs))), round(float(np.median(ys)))
            if self.inputs == 4:
                self.inputs += 1
                return "inspect_result", tool("effect"), {"scope": "public association, not proof of score"}
            self.inputs += 1
            return "produce_resource", tool("click", x=x, y=y), {"pixel_component_area": len(xs)}
        raise UncertainPixels("unsupported collection teacher")

    def math(self, state, raw):
        if self.stage == 1:
            self.stage = 2
            return "find_start", tool("find_ui", query="Start"), {}
        if self.stage == 2:
            self.stage = 3
            results = state.get("returned_results", [])
            ui = next((r.get("result", {}) for r in reversed(results) if r.get("tool") == "find_ui"), {})
            if ui.get("status") == "unique":
                x, y = map(round, ui["target"]["center"])
                return "start_input", tool("click", x=x, y=y), {"literal_label": "Start"}
            return "documented_start", tool("press_key", key="Enter", hold_ms=100), {"fallback": "documented control after uncertain UI"}
        if self.stage == 3:
            self.stage = 4
            return "verify_start", tool("verify_transition", snapshot_id="initial", kind="text_disappeared", query="Start"), {}
        if self.inputs >= self.max_inputs: raise UncertainPixels("bounded math demonstration complete")
        labels = self.ocr(raw)
        equations = [x for x in labels if "=" in x["text"] and x["box"][3]-x["box"][1] > 30 and x["score"] >= .7]
        if len(equations) != 1: raise UncertainPixels("arithmetic equation not uniquely readable")
        equation = equations[0]
        value = arithmetic(equation["text"])
        choices = []
        for label in labels:
            if label["box"][1] <= equation["box"][3] or label["box"][3]-label["box"][1] < 23 or label["score"] < .9:
                continue
            try: number = float(label["text"].replace("−", "-"))
            except ValueError: continue
            if abs(number-value) < 1e-6: choices.append(label)
        if len(choices) != 1: raise UncertainPixels("correct answer not uniquely readable")
        if self.last_equation == equation["text"]:
            raise WaitForPixels("same visible equation; wait without re-answering")
        label = choices[0]; self.inputs += 1; self.last_equation = equation["text"]
        return "arithmetic_answer", tool("click", x=round((label["box"][0]+label["box"][2])/2),
                                         y=round((label["box"][1]+label["box"][3])/2)), {"visible_equation": equation["text"], "visible_answer": label["text"]}

    def complete(self, request):
        from agent_runtime import payloads
        from structured_actions import order_required, validate_target
        state, images, _ = payloads(request["messages"])
        if not images: raise UncertainPixels("public screenshot missing")
        url = images[-1]["image_url"]["url"]
        raw = base64.b64decode(url.split(",", 1)[1], validate=True)
        try:
            kind, value, evidence = self.select(state, raw)
            value = order_required(value, request["response_schema"])
            validate_target(value, request["response_schema"])
        except (ValueError, SyntaxError, ZeroDivisionError) as error:
            raise UncertainPixels(str(error)) from error
        sid = len(self.records)+1
        self.records.append({"sample_id": sid, "request": copy.deepcopy(request), "target": value,
                             "kind": kind, "step": self.step,
                             "public_evidence": {**evidence, "image_sha256": hashlib.sha256(raw).hexdigest()}})
        return {"_sample_id": sid, "choices": [{"message": {"content": json.dumps(value)}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 0}}
