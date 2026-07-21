#!/usr/bin/env python3
"""Count Gemini 2.5 Flash input tokens for prompt + injected email."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from google.genai import local_tokenizer

from src.assemble_prompt import assemble_prompt, read_prompt
from src.eml_to_graph import parse_eml
from src.serialize_graph_email import serialize_headers_only

ACCURACY_RISKS = [
    "HTML sanitization: Graph may strip unsafe HTML unless Prefer: outlook.allow-unsafe-html is used.",
    "Header subset: production may filter internetMessageHeaders; use --header-allowlist if needed.",
    "Request wrapper: chat roles, tool schemas, or JSON schema overhead are not included by default.",
    "Encoding: EML-decoded HTML may differ slightly from Graph-returned HTML.",
]


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _token_count(tokenizer: local_tokenizer.LocalTokenizer, text: str | list[dict[str, Any]]) -> int:
    result = tokenizer.count_tokens(text)
    if hasattr(result, "total_tokens"):
        return int(result.total_tokens)
    return int(result)


def count_tokens(text: str, model: str) -> int:
    tokenizer = local_tokenizer.LocalTokenizer(model_name=model)
    return _token_count(tokenizer, text)


def count_tokens_api(
    prepared: str | list[dict[str, Any]], model: str
) -> int | None:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.count_tokens(model=model, contents=prepared)
        return int(response.total_tokens)
    except Exception as exc:
        print(f"API validation skipped: {exc}", file=sys.stderr)
        return None


def filter_headers(email_data: dict[str, Any], allowlist: list[str] | None) -> dict[str, Any]:
    if not allowlist:
        return email_data

    allowed = {name.lower() for name in allowlist}
    filtered = {
        **email_data,
        "internetMessageHeaders": [
            header
            for header in email_data["internetMessageHeaders"]
            if header["name"].lower() in allowed
        ],
    }
    return filtered


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate Gemini input tokens for prompt + Graph-style email injection."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--prompt", help="Path to prompt file (default: from config)")
    parser.add_argument("--eml", help="Path to EML file (default: from config)")
    parser.add_argument("--model", help="Gemini model name (default: from config)")
    parser.add_argument(
        "--email-format",
        choices=["json", "text"],
        default="json",
        help="How to serialize email data (default: json)",
    )
    parser.add_argument(
        "--email-position",
        choices=["start", "end"],
        default="end",
        help="Where to place email relative to prompt (default: end)",
    )
    parser.add_argument(
        "--header-allowlist",
        nargs="+",
        help="Only include these header names in metadata (case-insensitive)",
    )
    parser.add_argument(
        "--request-shape",
        choices=["flat", "user_role"],
        default="flat",
        help="Count tokens for flat string or user-role content wrapper",
    )
    parser.add_argument(
        "--wrapper-json",
        help="Path to JSON file merged into request-shape wrapper for extra overhead",
    )
    parser.add_argument(
        "--price-per-million",
        type=float,
        help="Input price per million tokens for cost estimate",
    )
    return parser


def prepare_contents(full_input: str, request_shape: str, wrapper_json: Path | None) -> str | list[dict[str, Any]]:
    if request_shape == "flat":
        return full_input

    contents: list[dict[str, Any]] = [
        {"role": "user", "parts": [{"text": full_input}]},
    ]

    if wrapper_json and wrapper_json.exists():
        with wrapper_json.open(encoding="utf-8") as f:
            wrapper = json.load(f)
        if isinstance(wrapper, dict) and "contents" in wrapper:
            return wrapper["contents"]
        return wrapper

    return contents


def count_prepared_contents(
    prepared: str | list[dict[str, Any]], model: str
) -> int:
    tokenizer = local_tokenizer.LocalTokenizer(model_name=model)
    return _token_count(tokenizer, prepared)


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(Path(args.config))

    prompt_path = Path(args.prompt or config.get("prompt_path", "input.txt"))
    eml_path = Path(args.eml or config.get("eml_path", "example.eml"))
    model = args.model or config.get("model", "gemini-2.5-flash")
    price_per_million = args.price_per_million
    if price_per_million is None:
        price_per_million = config.get("input_price_per_million_tokens")

    prompt_text = read_prompt(prompt_path)
    if not prompt_text.strip():
        print(
            f"Warning: prompt file {prompt_path} is empty; token count will exclude prompt text.",
            file=sys.stderr,
        )

    email_data = parse_eml(eml_path)
    email_data = filter_headers(email_data, args.header_allowlist)

    full_input = assemble_prompt(
        prompt_text,
        email_data,
        email_position=args.email_position,
        email_format=args.email_format,
    )

    wrapper_path = Path(args.wrapper_json) if args.wrapper_json else None
    prepared = prepare_contents(full_input, args.request_shape, wrapper_path)

    total_tokens = count_prepared_contents(prepared, model)

    headers_text = serialize_headers_only(email_data, fmt=args.email_format)
    subject_text = email_data["subject"]
    html_text = email_data["body"]["content"]

    prompt_tokens = count_tokens(prompt_text, model)
    headers_tokens = count_tokens(headers_text, model)
    subject_tokens = count_tokens(subject_text, model)
    html_tokens = count_tokens(html_text, model)
    segment_sum = prompt_tokens + headers_tokens + subject_tokens + html_tokens

    api_total = count_tokens_api(prepared, model)

    print(f"Model: {model}")
    print("---")
    print(f"Prompt ({prompt_path}):           {prompt_tokens:,} tokens")
    print(f"Email metadata (headers):     {headers_tokens:,} tokens")
    print(f"Email subject:                {subject_tokens:,} tokens")
    print(f"Email HTML body:              {html_tokens:,} tokens")
    print(f"Segment sum (informational):  {segment_sum:,} tokens")
    print("---")
    print(f"TOTAL INPUT (authoritative):  {total_tokens:,} tokens   <-- use for billing")
    print("---")
    print(
        "Chars: "
        f"prompt={len(prompt_text):,}, "
        f"email={len(full_input) - len(prompt_text):,}, "
        f"total={len(full_input):,}"
    )

    if api_total is not None:
        match = "match" if api_total == total_tokens else "mismatch"
        print(f"API validation: {api_total:,} ({match})")
    else:
        print("API validation: skipped (set GEMINI_API_KEY or GOOGLE_API_KEY)")

    if price_per_million is not None:
        estimated_cost = (total_tokens / 1_000_000) * price_per_million
        print(f"Estimated input cost: ${estimated_cost:.6f}  ({price_per_million}/M tokens)")

    print("---")
    print("Accuracy risks:")
    for risk in ACCURACY_RISKS:
        print(f"  - {risk}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
