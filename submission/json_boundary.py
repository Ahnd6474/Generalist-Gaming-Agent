"""Stop generation at one complete JSON object; do not recover arbitrary prefixes."""

import json


def complete_json_object(text):
    text = text.lstrip()
    if text.startswith("<think>"):
        if "</think>" not in text:
            return False
        text = text.split("</think>", 1)[1].lstrip()
    fence = chr(96) * 3
    fenced = text.startswith(fence)
    if fenced:
        if "\n" not in text:
            return False
        first, text = text.split("\n", 1)
        if first.lower() not in {fence, fence + "json"}:
            return False
    try:
        value, end = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return False
    tail = text[end:].strip()
    return isinstance(value, dict) and (tail == fence if fenced else tail == "")
