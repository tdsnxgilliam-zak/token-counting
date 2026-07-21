"""Serialize Graph-shaped email data into a string for model input."""

from __future__ import annotations

import json
from typing import Any, Literal


def serialize_graph_email(
    email_data: dict[str, Any],
    fmt: Literal["json", "text"] = "json",
) -> str:
    """Serialize email fields for injection into the model prompt."""
    if fmt == "json":
        return _serialize_json(email_data)
    if fmt == "text":
        return _serialize_text(email_data)
    raise ValueError(f"Unsupported format: {fmt}")


def _serialize_json(email_data: dict[str, Any]) -> str:
    payload = {
        "internetMessageHeaders": email_data["internetMessageHeaders"],
        "subject": email_data["subject"],
        "body": email_data["body"],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _serialize_text(email_data: dict[str, Any]) -> str:
    lines: list[str] = ["Email Basic Info:"]
    for header in email_data["internetMessageHeaders"]:
        lines.append(f"{header['name']}: {header['value']}")

    lines.append("")
    lines.append(f"Email Subject: {email_data['subject']}")
    lines.append("")
    lines.append("Email Content:")
    lines.append(email_data["body"]["content"])
    return "\n".join(lines)


def serialize_headers_only(email_data: dict[str, Any], fmt: Literal["json", "text"] = "json") -> str:
    """Serialize only the metadata headers portion."""
    if fmt == "json":
        payload = {"internetMessageHeaders": email_data["internetMessageHeaders"]}
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    lines = ["Email Basic Info:"]
    for header in email_data["internetMessageHeaders"]:
        lines.append(f"{header['name']}: {header['value']}")
    return "\n".join(lines)
