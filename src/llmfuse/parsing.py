import json
import re
from typing import Any

THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks and surrounding whitespace."""

    return THINK.sub("", text).strip()


def extract_json(text: str) -> Any:
    """Return the JSON object in a reply, ignoring <think> blocks and any text around it.
    Raises ValueError if there is no valid JSON object."""
    
    text = strip_thinking(text)

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("No valid JSON object found")

    return json.loads(text[start : end + 1])

