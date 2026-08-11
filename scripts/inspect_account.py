#!/usr/bin/env python3
"""One-shot browser inspection for recovering already-created Doubao tasks."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from playwright.async_api import async_playwright


SESSION = Path("/var/lib/doubao2api-lab/session.json")
OUTPUT = Path("/var/lib/doubao2api-lab/browser-inspect.json")
SCREENSHOT = Path("/var/lib/doubao2api-lab/browser-inspect.png")


def _interesting(value: Any, path: str = "") -> Any:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            lowered = str(key).lower()
            if any(token in lowered for token in ("cookie", "token", "csrf", "passport", "user")):
                continue
            selected = _interesting(child, child_path)
            if selected not in (None, {}, []):
                if any(token in lowered for token in (
                    "task", "thread", "conversation", "message", "content_type",
                    "status", "state", "model", "video", "url", "id", "title",
                )) or isinstance(selected, (dict, list)):
                    result[str(key)] = selected
        return result
    if isinstance(value, list):
        return [_interesting(item, path) for item in value[:50] if _interesting(item, path) not in (None, {}, [])]
    if isinstance(value, (str, int, float, bool)):
        text = str(value)
        if len(text) > 1000:
            text = text[:1000]
        if path.lower().endswith("url") and not text.startswith("https://"):
            return None
        return text
    return None


async def main() -> None:
    session = json.loads(SESSION.read_text(encoding="utf-8"))
    cookies = [
        {"name": name, "value": value, "domain": ".doubao.com", "path": "/", "secure": True}
        for name, value in session.get("cookies", {}).items()
    ]
    captured: list[dict[str, Any]] = []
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
            url = response.url
            if not any(token in url for token in ("samantha", "thread", "conversation", "task")):
                return
            item: dict[str, Any] = {"url": url.split("?", 1)[0], "status": response.status}
            try:
                body = await response.text()
                if len(body) <= 4 * 1024 * 1024:
                    try:
                        parsed = json.loads(body)
                    except json.JSONDecodeError:
                        parsed = None
                    if parsed is not None:
                        item["data"] = _interesting(parsed)
            except Exception:
                pass
            captured.append(item)

        page.on("response", capture)
        await page.goto("https://www.doubao.com/chat/thread/list", wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_timeout(30000)
        visible_text = (await page.locator("body").inner_text())[:20000]
        await page.screenshot(path=str(SCREENSHOT), full_page=True)
        await browser.close()

    OUTPUT.write_text(
        json.dumps({"page_url": page.url, "visible_text": visible_text, "responses": captured}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.chmod(OUTPUT, 0o600)
    os.chmod(SCREENSHOT, 0o600)
    print(json.dumps({"responses": len(captured), "output": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
