"""Parse an EML file into Microsoft Graph-shaped email fields."""

from __future__ import annotations

import email
from email import policy
from pathlib import Path
from typing import Any


def parse_eml(path: str | Path) -> dict[str, Any]:
    """Parse an EML file into Graph API-shaped fields.

    Returns a dict with:
      - internetMessageHeaders: list of {name, value} dicts
      - subject: decoded subject string
      - body: {contentType: "html", content: "..."}
    """
    path = Path(path)
    with path.open("rb") as f:
        msg = email.message_from_binary_file(f, policy=policy.default)

    headers = [{"name": name, "value": value} for name, value in msg.items()]
    subject = msg.get("Subject", "") or ""

    html_content = _extract_html_body(msg)

    return {
        "internetMessageHeaders": headers,
        "subject": subject,
        "body": {
            "contentType": "html",
            "content": html_content,
        },
    }


def _extract_html_body(msg: email.message.Message) -> str:
    """Extract the first top-level text/html part, excluding attachments."""
    if not msg.is_multipart():
        if msg.get_content_type() == "text/html":
            return _get_decoded_content(msg)
        return ""

    for part in msg.walk():
        if part.get_content_maintype() == "multipart":
            continue
        if part.get("Content-Disposition", "").lower().startswith("attachment"):
            continue
        if part.get_content_type() == "text/html":
            return _get_decoded_content(part)

    return ""


def _get_decoded_content(part: email.message.Message) -> str:
    content = part.get_content()
    if isinstance(content, str):
        return content
    if isinstance(content, bytes):
        charset = part.get_content_charset() or "utf-8"
        return content.decode(charset, errors="replace")
    return str(content)
