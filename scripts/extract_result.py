#!/usr/bin/env python3
"""Extract and download the best generated video from a captured conversation."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse
from urllib.request import Request, urlopen


SOURCE = Path("/var/lib/doubao2api-lab/video-result.json")
OUTPUT = Path("/var/lib/doubao2api-lab/output/seedance-mini-current.mp4")


def walk(value: Any) -> Iterator[Any]:
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                yield from walk(json.loads(stripped))
            except json.JSONDecodeError:
                pass


def main() -> int:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    candidates: list[tuple[int, str, dict[str, Any]]] = []
    for item in walk(payload):
        if not isinstance(item, dict) or "video_model" not in item:
            continue
        model = item["video_model"]
        if isinstance(model, str):
            try:
                model = json.loads(model)
            except json.JSONDecodeError:
                continue
        if not isinstance(model, dict):
            continue
        for details in (model.get("video_list") or {}).values():
            if not isinstance(details, dict) or not details.get("main_url"):
                continue
            try:
                url = base64.b64decode(details["main_url"]).decode("utf-8")
            except Exception:
                continue
            score = int(details.get("vwidth") or 0) * int(details.get("vheight") or 0)
            candidates.append((score, url, {**details, "video_duration": model.get("video_duration")}))
    if not candidates:
        print(json.dumps({"status": "failed", "error": "no video_model found"}))
        return 4
    _, url, details = max(candidates, key=lambda candidate: candidate[0])
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise RuntimeError("result URL must be HTTPS")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=180) as response:
        with OUTPUT.open("wb") as handle:
            copied = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                copied += len(chunk)
                if copied > 512 * 1024 * 1024:
                    raise RuntimeError("result exceeds 512 MiB")
                handle.write(chunk)
    os.chmod(OUTPUT, 0o600)
    print(json.dumps({
        "status": "success",
        "output": str(OUTPUT),
        "bytes": OUTPUT.stat().st_size,
        "width": details.get("vwidth"),
        "height": details.get("vheight"),
        "fps": details.get("fps"),
        "duration": details.get("video_duration"),
        "definition": details.get("definition"),
        "host": parsed.hostname,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
