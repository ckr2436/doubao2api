#!/usr/bin/env python3
"""Isolated Doubao web-session validation helper.

This intentionally avoids the upstream Playwright-backed server.  QR login is
performed over the Doubao passport endpoints and generation uses the direct
HTTP client.  Session material is written with owner-only permissions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from doubao2api.client import DoubaoChatClient
from doubao2api.qr_login import QRLogin, QRStatus


def _atomic_private_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        os.chmod(path, 0o600)
    finally:
        if temp.exists():
            temp.unlink()


def login(session_file: Path, qr_file: Path, timeout_seconds: int) -> int:
    done = threading.Event()
    outcome = {"result": None}

    def on_status(status: QRStatus, message: str) -> None:
        print(json.dumps({"status": status.value, "message": message}, ensure_ascii=False), flush=True)

    def on_done(result) -> None:
        outcome["result"] = result
        done.set()

    qr = QRLogin()
    qr.TIMEOUT_SEC = timeout_seconds
    qr.start(on_status=on_status, on_done=on_done)
    for _ in range(100):
        if qr.qrcode_data:
            qr_file.parent.mkdir(parents=True, exist_ok=True)
            qr_file.write_bytes(qr.qrcode_data)
            os.chmod(qr_file, 0o600)
            print(json.dumps({"qr_file": str(qr_file)}, ensure_ascii=False), flush=True)
            break
        if done.wait(0.1):
            break
    else:
        qr.cancel()
        print(json.dumps({"error": "QR image was not produced"}), flush=True)
        return 2

    done.wait(timeout_seconds + 10)
    result = outcome["result"]
    if result is None or result.status != QRStatus.CONFIRMED or not result.sessionid:
        error = getattr(result, "error", "login did not complete")
        print(json.dumps({"status": "failed", "error": error}, ensure_ascii=False), flush=True)
        return 3

    _atomic_private_json(
        session_file,
        {"cookies": result.cookies, "params": result.device_params},
    )
    print(json.dumps({"status": "success", "session_file": str(session_file)}, ensure_ascii=False), flush=True)
    return 0


def _download_https(url: str, output: Path) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise RuntimeError("video result URL is not HTTPS")
    output.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=180) as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > 512 * 1024 * 1024:
            raise RuntimeError("video result exceeds 512 MiB")
        with output.open("wb") as handle:
            copied = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                copied += len(chunk)
                if copied > 512 * 1024 * 1024:
                    raise RuntimeError("video result exceeds 512 MiB")
                handle.write(chunk)


async def generate(session_file: Path, prompt: str, ratio: str, output: Path) -> int:
    client = DoubaoChatClient.from_session(
        str(session_file),
        timeout_seconds=360,
        captcha_handler=None,
    )
    async with client:
        result = await client.generate_video_current(
            prompt=prompt,
            ratio=ratio,
            duration=4,
            timeout=600,
        )
    if not result.videos:
        raw_path = output.with_suffix(".submit.sse")
        if client.last_video_raw:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(client.last_video_raw, encoding="utf-8")
            os.chmod(raw_path, 0o600)
        print(
            json.dumps(
                {
                    "status": "failed",
                    "error": "provider returned no video",
                    "diagnostics": client.last_video_diagnostics,
                    "raw_diagnostics": str(raw_path) if client.last_video_raw else None,
                },
                ensure_ascii=False,
            )
        )
        return 4
    video = result.videos[0]
    await asyncio.to_thread(_download_https, video.video_url, output)
    print(
        json.dumps(
            {
                "status": "success",
                "output": str(output),
                "width": video.width,
                "height": video.height,
                "duration": video.duration,
                "result_host": urlparse(video.video_url).hostname,
            },
            ensure_ascii=False,
        )
    )
    return 0


async def poll(session_file: Path, conversation_id: str, output: Path) -> int:
    client = DoubaoChatClient.from_session(
        str(session_file),
        timeout_seconds=120,
        captcha_handler=None,
    )
    async with client:
        result = await client.fetch_generated_videos(conversation_id)
    if not result.videos:
        raw_path = output.with_suffix(".poll.json")
        if client.last_video_raw:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(client.last_video_raw, encoding="utf-8")
            os.chmod(raw_path, 0o600)
        print(json.dumps({"status": "pending", "conversation_id": conversation_id}, ensure_ascii=False))
        return 4
    video = result.videos[0]
    await asyncio.to_thread(_download_https, video.video_url, output)
    print(json.dumps({
        "status": "success",
        "conversation_id": conversation_id,
        "output": str(output),
        "width": video.width,
        "height": video.height,
        "duration": video.duration,
        "result_host": urlparse(video.video_url).hostname,
    }, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, default=Path("/var/lib/doubao2api-lab/session.json"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    login_parser = subparsers.add_parser("login")
    login_parser.add_argument("--qr", type=Path, default=Path("/var/lib/doubao2api-lab/qr.png"))
    login_parser.add_argument("--timeout", type=int, default=300)
    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--prompt", required=True)
    generate_parser.add_argument("--ratio", default="9:16")
    generate_parser.add_argument("--output", type=Path, default=Path("/var/lib/doubao2api-lab/output/test.mp4"))
    poll_parser = subparsers.add_parser("poll")
    poll_parser.add_argument("conversation_id")
    poll_parser.add_argument("--output", type=Path, default=Path("/var/lib/doubao2api-lab/output/polled.mp4"))
    args = parser.parse_args()

    if args.command == "login":
        return login(args.session, args.qr, max(60, min(args.timeout, 600)))
    if args.command == "poll":
        return asyncio.run(poll(args.session, args.conversation_id, args.output))
    return asyncio.run(generate(args.session, args.prompt, args.ratio, args.output))


if __name__ == "__main__":
    sys.exit(main())
