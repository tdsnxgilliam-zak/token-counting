"""Assemble the full model input from prompt text and email data."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from src.serialize_graph_email import serialize_graph_email


def read_prompt(path: str | Path) -> str:
    """Read prompt file preserving original line endings."""
    return Path(path).read_text(encoding="utf-8")


def assemble_prompt(
    prompt_text: str,
    email_data: dict[str, Any],
    *,
    email_position: Literal["start", "end"] = "end",
    email_format: Literal["json", "text"] = "json",
    separator: str = "\n\n",
) -> str:
    """Combine prompt text with serialized email data."""
    serialized_email = serialize_graph_email(email_data, fmt=email_format)

    if email_position == "start":
        return serialized_email + separator + prompt_text
    return prompt_text + separator + serialized_email
