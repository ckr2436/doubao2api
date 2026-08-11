#!/usr/bin/env python3
"""Watch one existing Doubao conversation for an asynchronously generated video."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright


async def main(conversation_id: str, timeout: int) -> int:
    session = json.loads(Path("/var/lib/doubao2api-lab/session.json").read_text(encoding="utf-8"))
    cookies = [
        {"name": name, "value": value, "domain": ".doubao.com", "path": "/", "secure": True}
        for name, value in session.get("cookies", {}).items()
    ]
    network: list[dict[str, object]] = []
    found: list[dict[str, str]] = []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path="/usr/bin/chromium-browser",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = await browser.new_context(locale="zh-CN", viewport={"width": 1440, "height": 1000})
        await context.add_cookies(cookies)
        page = await context.new_page()

        async def capture(response) -> None:
            if not any(token in response.url for token in ("chain/single", "video", "task", "message")):
                return
            item: dict[str, object] = {
                "url": response.url.split("?", 1)[0],
                "status": response.status,
                "method": response.request.method,
                "post_data": response.request.post_data,
            }
            try:
                request_headers = await response.request.all_headers()
                item["headers"] = {
                    key: value for key, value in request_headers.items()
                    if key.lower() in {
                        "accept", "content-type", "agw-js-conv", "x-secsdk-csrf-token",
                        "x-tt-env", "x-use-ppe", "x-requested-with",
                    }
                }
            except Exception:
                pass
            if "chain/single" in response.url:
                try:
                    body = await response.text()
                    if len(body) <= 8 * 1024 * 1024:
                        item["body"] = json.loads(body)
                except Exception:
                    pass
            network.append(item)

        page.on("response", capture)
        await page.goto(
            f"https://www.doubao.com/chat/{conversation_id}",
            wait_until="domcontentloaded",
            timeout=60000,
        )
        for _ in range(max(1, timeout // 5)):
            await page.wait_for_timeout(5000)
            found = await page.locator("video").evaluate_all(
                "elements => elements.map(element => ({src: element.currentSrc || element.src || '', poster: element.poster || ''}))"
            )
            if any(item.get("src") for item in found):
                break
        text = (await page.locator("body").inner_text())[-12000:]
        screenshot = Path("/var/lib/doubao2api-lab/video-result.png")
        await page.screenshot(path=str(screenshot), full_page=True)
        await browser.close()

    output = Path("/var/lib/doubao2api-lab/video-result.json")
    output.write_text(
        json.dumps({"conversation_id": conversation_id, "videos": found, "text": text, "network": network}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.chmod(output, 0o600)
    os.chmod(screenshot, 0o600)
    print(json.dumps({"videos": len(found), "output": str(output)}, ensure_ascii=False))
    return 0 if any(item.get("src") for item in found) else 4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("conversation_id")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.conversation_id, max(30, min(args.timeout, 600)))))
