#!/usr/bin/env python3
"""Capture and abort the current Doubao web video request payload."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright


async def main() -> None:
    session = json.loads(Path("/var/lib/doubao2api-lab/session.json").read_text(encoding="utf-8"))
    cookies = [
        {"name": name, "value": value, "domain": ".doubao.com", "path": "/", "secure": True}
        for name, value in session.get("cookies", {}).items()
    ]
    captured: list[dict[str, str | None]] = []
    captured_event = asyncio.Event()
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path="/usr/bin/chromium-browser",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = await browser.new_context(locale="zh-CN", viewport={"width": 1440, "height": 1000})
        await context.add_cookies(cookies)
        page = await context.new_page()

        async def intercept(route) -> None:
            request = route.request
            if request.method == "POST" and any(token in request.url for token in ("completion", "generate", "task")):
                captured.append({
                    "url": request.url.split("?", 1)[0],
                    "method": request.method,
                    "post_data": request.post_data,
                })
                captured_event.set()
                await route.abort("blockedbyclient")
                return
            await route.continue_()

        await page.route("**/*", intercept)
        await page.goto("https://www.doubao.com/chat/", wait_until="domcontentloaded", timeout=60000)
        await page.get_by_text("AI 创作", exact=True).first.click(timeout=30000)
        await page.wait_for_timeout(4000)
        await page.get_by_text("视频", exact=True).first.click(timeout=30000)
        await page.wait_for_timeout(3000)
        editor = page.locator("[contenteditable='true']").first
        await editor.fill("协议抓取测试，不提交生成")
        await editor.press("Enter")
        try:
            await asyncio.wait_for(captured_event.wait(), timeout=10)
        except TimeoutError:
            buttons = page.locator("button")
            await buttons.nth(15).click()
            await asyncio.wait_for(captured_event.wait(), timeout=10)
        await browser.close()

    output = Path("/var/lib/doubao2api-lab/video-request.json")
    output.write_text(json.dumps(captured, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(output, 0o600)
    print(json.dumps({"captured": len(captured), "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
