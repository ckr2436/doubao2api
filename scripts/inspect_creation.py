#!/usr/bin/env python3
"""Open Doubao AI creation UI without submitting and list loaded assets."""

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
    resources: list[str] = []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path="/usr/bin/chromium-browser",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = await browser.new_context(locale="zh-CN", viewport={"width": 1440, "height": 1000})
        await context.add_cookies(cookies)
        page = await context.new_page()
        page.on("response", lambda response: resources.append(response.url) if response.url.endswith(".js") else None)
        await page.goto("https://www.doubao.com/chat/", wait_until="domcontentloaded", timeout=60000)
        await page.get_by_text("AI 创作", exact=True).first.click(timeout=30000)
        await page.wait_for_timeout(5000)
        await page.get_by_text("视频", exact=True).first.click(timeout=30000)
        await page.wait_for_timeout(4000)
        await page.get_by_text("自动 · 10s", exact=True).first.click(timeout=30000)
        await page.wait_for_timeout(3000)
        text = (await page.locator("body").inner_text())[:30000]
        controls = await page.locator("textarea,input,[contenteditable='true'],button").evaluate_all(
            """elements => elements.map((element, index) => ({
                index,
                tag: element.tagName,
                type: element.getAttribute('type'),
                placeholder: element.getAttribute('placeholder'),
                ariaLabel: element.getAttribute('aria-label'),
                text: (element.innerText || element.value || '').slice(0, 200),
                contenteditable: element.getAttribute('contenteditable'),
                disabled: !!element.disabled
            }))"""
        )
        screenshot = Path("/var/lib/doubao2api-lab/creation-ui.png")
        await page.screenshot(path=str(screenshot), full_page=True)
        url = page.url
        await browser.close()
    output = Path("/var/lib/doubao2api-lab/creation-ui.json")
    output.write_text(json.dumps({"url": url, "text": text, "controls": controls, "resources": resources}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(output, 0o600)
    os.chmod(screenshot, 0o600)
    print(json.dumps({"url": url, "resources": len(resources)}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
