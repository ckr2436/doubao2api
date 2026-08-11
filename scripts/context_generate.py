#!/usr/bin/env python3
"""Generate one bounded Seedance Mini test from an in-memory browser session.

The GMV worker sends the encrypted-at-rest browser context over stdin.  This
helper never writes cookies to disk and prints only a redacted result envelope.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from doubao2api.client import (
    DoubaoChatClient,
    DoubaoRateLimitError,
    GeneratedVideo,
    VideoGenerationResult,
    _raise_if_video_response_rejected,
    _walk_json_values,
)
from playwright.async_api import async_playwright


ALLOWED_REFERENCE_ROOT = Path("/data/gmv_ops").resolve()
CHROMIUM_EXECUTABLE = os.environ.get(
    "DOUBAO_CHROMIUM_EXECUTABLE", "/usr/bin/chromium-browser"
)
DOUBAO_AI_CREATE_URL = "https://www.doubao.com/chat/create-image"
DOUBAO_ACCOUNT_INFO_URL = "https://www.doubao.com/passport/account/info/v2/"
DOUBAO_VIDEO_PROMPT_MAX_CHARACTERS = 500
DOUBAO_AUTH_PROBE_MAX_BYTES = 1024 * 1024


def _conversation_id_from_page_url(url: str) -> str:
    """Extract Doubao's durable conversation id from a post-submit URL.

    The page navigates to ``/chat/<numeric-id>`` as soon as the signed video
    request is accepted.  On a slow SSE connection that navigation can happen
    before Playwright receives the response body.  Treating the missing body
    as an unsent request allows a second paid submit, even though the remote
    conversation already exists.  Only the exact numeric chat path is trusted;
    editor, create-image, security and arbitrary URLs remain unaccepted.
    """
    try:
        parsed = urlsplit(str(url or ""))
    except ValueError:
        return ""
    if parsed.scheme != "https" or parsed.hostname not in {
        "doubao.com",
        "www.doubao.com",
    }:
        return ""
    match = re.fullmatch(r"/chat/(\d{8,128})/?", parsed.path)
    return str(match.group(1)) if match else ""


def _page_owned_pending_result(page, *, prompt: str) -> VideoGenerationResult | None:
    conversation_id = _conversation_id_from_page_url(str(getattr(page, "url", "") or ""))
    if not conversation_id:
        return None
    return VideoGenerationResult(prompt=prompt, conversation_id=conversation_id)


def _classify_account_info(*, status: int, url: str, body: bytes) -> dict:
    """Classify Doubao's account endpoint without exposing identity data.

    The chat page is now a static application shell: authenticated and
    anonymous requests both return HTTP 200 and it no longer contains a
    server-rendered ``is_login`` marker.  The web application itself resolves
    login state through ``/passport/account/info/v2/``.  Treat only its
    explicit success envelope plus a non-empty account identifier as proof of
    authentication; the anonymous error code is the only auth-required case.
    Everything else stays inconclusive and is retried without opening Chrome.
    """
    normalized_url = str(url or "")
    if "security/doubao-region-ban" in normalized_url:
        return {
            "status": "failed",
            "error": "当前豆包账号的固定网络出口不支持访问。",
            "error_code": "doubao_region_restricted",
        }
    if int(status) != 200 or not normalized_url.startswith(DOUBAO_ACCOUNT_INFO_URL):
        return {
            "status": "failed",
            "error": "豆包账号网络探测暂时失败。",
            "error_code": "doubao_auth_probe_inconclusive",
        }
    if len(body) > DOUBAO_AUTH_PROBE_MAX_BYTES:
        return {
            "status": "failed",
            "error": "豆包账号接口响应超过安全探测上限。",
            "error_code": "doubao_auth_probe_inconclusive",
        }
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    data = payload.get("data") if isinstance(payload, dict) else None
    message = (
        str(payload.get("message") or "").strip().lower()
        if isinstance(payload, dict)
        else ""
    )
    identifiers = (
        data.get("user_id"),
        data.get("user_id_str"),
        data.get("sec_user_id"),
    ) if isinstance(data, dict) else ()
    has_account_identifier = any(
        str(value or "").strip("0") for value in identifiers
    )
    if message == "success" and has_account_identifier:
        return {"status": "authenticated"}
    if (
        message == "error"
        and isinstance(data, dict)
        and int(data.get("error_code") or 0) == 13
        and not has_account_identifier
    ):
        return {"status": "auth_required"}
    return {
        "status": "failed",
        "error": "豆包账号接口未返回可验证的认证状态。",
        "error_code": "doubao_auth_probe_inconclusive",
    }


def _poll_progress_diagnostic(raw: str) -> dict:
    """Return structural progress only; never echo conversation text.

    A conversation id is created before Seedance necessarily starts a real
    generation.  The pool needs to distinguish that silent two-message shell
    from a conversation that has produced model content, without returning
    prompts, cookies, or raw upstream payloads to GMV.
    """
    try:
        payload = json.loads(str(raw or ""))
    except (TypeError, json.JSONDecodeError):
        return {
            "state": "invalid_payload",
            "message_count": 0,
            "bot_message_count": 0,
            "bot_content_count": 0,
            "video_model_count": 0,
        }
    messages = (
        ((payload.get("downlink_body") or {}).get("pull_singe_chain_downlink_body") or {})
        .get("messages")
        if isinstance(payload, dict)
        else []
    )
    if not isinstance(messages, list):
        messages = []
    bot_messages = [
        item
        for item in messages
        if isinstance(item, dict) and int(item.get("user_type") or 0) == 2
    ]
    def has_text_content(value: object, *, depth: int = 0) -> bool:
        """Recognize provider text envelopes without returning their text.

        Doubao currently nests assistant prose below
        ``content_block[].content.text_block.text``.  Older responses used a
        top-level ``content`` string.  Treat both as one structural signal so
        a text-only turn can leave the account lease after the bounded grace
        period instead of occupying the poll queue until the one-hour timeout.
        """
        if depth > 12:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, dict):
            # Ignore arbitrary provider metadata strings.  Only documented
            # text-envelope keys may prove that the assistant answered with
            # prose; otherwise an empty message shell containing a status or
            # model identifier would be rotated prematurely.
            return any(
                has_text_content(item, depth=depth + 1)
                for key, item in value.items()
                if str(key) in {
                    "content",
                    "content_block",
                    "payload",
                    "text",
                    "text_block",
                }
            )
        if isinstance(value, list):
            return any(
                has_text_content(item, depth=depth + 1)
                for item in value
            )
        return False

    bot_content_count = sum(
        1
        for item in bot_messages
        if has_text_content(item.get("content"))
        or has_text_content(item.get("content_block"))
        or has_text_content(item.get("payload"))
    )
    def count_named_nodes(value: object, key_name: str, *, depth: int = 0) -> int:
        if depth > 20:
            return 0
        if isinstance(value, dict):
            return sum(
                (1 if str(key) == key_name else 0)
                + count_named_nodes(item, key_name, depth=depth + 1)
                for key, item in value.items()
            )
        if isinstance(value, list):
            return sum(
                count_named_nodes(item, key_name, depth=depth + 1)
                for item in value
            )
        return 0

    video_model_count = count_named_nodes(payload, "video_model")
    # Doubao can place a policy refusal inside nested message payload fields
    # that are not represented by the legacy top-level ``content`` counter.
    # Detect only stable refusal markers and return a structural class; never
    # expose the provider's conversation text to GMV logs or API responses.
    bot_text = json.dumps(bot_messages, ensure_ascii=False, separators=(",", ":"))
    content_rejected = any(
        marker in bot_text
        for marker in (
            "版权相关限制",
            "暂时无法创作对应的内容",
            "该内容暂不支持生成",
        )
    )
    # A conversation may contain explanatory/policy prose alongside an
    # already-created video node.  The media node is authoritative and must
    # win so a completed generation is not rotated or duplicated.
    if video_model_count:
        state = "video_ready"
    elif content_rejected:
        state = "content_rejected"
    elif bot_content_count or len(messages) >= 3:
        state = "assistant_progress"
    else:
        state = "silent_conversation"
    return {
        "state": state,
        "message_count": len(messages),
        "bot_message_count": len(bot_messages),
        "bot_content_count": bot_content_count,
        "video_model_count": video_model_count,
        "content_rejected": content_rejected,
    }


def _failure_result(exc: Exception) -> dict:
    """Map one redacted upstream failure to a stable account-pool signal."""
    provider_code = str(getattr(exc, "code", "") or "").strip()
    public_message = str(getattr(exc, "public_message", "") or "").strip()
    if provider_code:
        return {
            "status": "failed",
            "error": public_message or "豆包拒绝了当前视频请求。",
            "error_code": provider_code,
        }
    message = f"{type(exc).__name__}: {str(exc)[:500]}"
    lowered = message.lower()
    if "doubao_membership_required" in lowered or (
        "加强套餐" in message and any(word in message for word in ("专属", "开通"))
    ):
        return {
            "status": "failed",
            "error": "当前豆包账号不支持请求的时长，需要加强套餐。",
            "error_code": "doubao_membership_required",
        }
    if any(marker in lowered for marker in ("(401)", "(403)", "login required", "not logged")):
        return {"status": "auth_required"}
    if any(
        marker in lowered
        for marker in (
            '"quota"',
            "quota exhausted",
            "quota not enough",
            "insufficient quota",
            "额度不足",
            "额度已用完",
            "免费次数已用完",
            "今日次数已用完",
        )
    ):
        return {
            "status": "failed",
            "error": "Doubao account quota is temporarily exhausted",
            "error_code": "doubao_quota_exhausted",
        }
    if any(
        marker in lowered
        for marker in (
            "target page, context or browser has been closed",
            "managed doubao browser did not become ready",
            "browsertype.connect_over_cdp",
        )
    ):
        return {
            "status": "failed",
            "error": "豆包账号浏览器连接暂时不稳定，系统将切换账号重试。",
            "error_code": "doubao_browser_unstable",
        }
    if any(
        marker in lowered
        for marker in (
            "doubao video composer did not become ready",
            "doubao video composer has no usable send control",
            "doubao video composer is not ready to submit",
        )
    ):
        return {
            "status": "failed",
            "error": "豆包视频生成器暂时不可用，系统将切换账号重试。",
            "error_code": "doubao_composer_unavailable",
            # Bounded, credential-free internal evidence.  The platform
            # client keeps the public message above; operators can still tell
            # whether the failure was editor discovery, send-control lookup,
            # request-contract validation, or acknowledgement timeout.
            "diagnostic": message[:500],
        }
    stage_match = re.search(r"\[stage=([a-z0-9_:-]{1,64})\]", lowered)
    diagnostic = f"exception={type(exc).__name__}"
    if stage_match:
        diagnostic += f" stage={stage_match.group(1)}"
    return {
        "status": "failed",
        "error": message,
        "error_code": "doubao_failed",
        # Never copy arbitrary exception text here: it may contain request
        # details. The exception type and bounded stage marker are sufficient
        # to distinguish browser-contract failures in the operator journal.
        "diagnostic": diagnostic,
    }


def _risk_result(exc: DoubaoRateLimitError) -> dict:
    if int(exc.code) == 710022004:
        return {"status": "captcha_required", "error_code": int(exc.code)}
    return {
        "status": "failed",
        "error": "Doubao account is temporarily rate limited",
        "error_code": "doubao_risk_rate_limited",
        # Numeric risk codes are not credentials and are essential for
        # distinguishing an account cooldown from browser-contract drift.
        # The platform client keeps this bounded diagnostic out of task/UI
        # state and writes it only to the operator journal.
        "diagnostic": f"risk_code={int(exc.code)}",
    }


def _reference_paths(value: object) -> list[Path]:
    items = value if isinstance(value, list) else []
    if len(items) > 10:
        raise ValueError("Seedance Mini supports at most 10 reference images")
    result: list[Path] = []
    seen_digests: dict[str, int] = {}
    for position, item in enumerate(items, start=1):
        resolved = Path(str(item or "")).expanduser().resolve()
        if not resolved.is_relative_to(ALLOWED_REFERENCE_ROOT):
            raise ValueError("reference image is outside managed storage")
        if not resolved.is_file() or resolved.stat().st_size <= 0:
            raise ValueError("reference image is unavailable")
        if resolved.stat().st_size > 10 * 1024 * 1024:
            raise ValueError("reference image exceeds 10 MiB")
        if resolved.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError("reference image type is unsupported")
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if digest in seen_digests:
            raise ValueError(
                f"reference image {position} duplicates image "
                f"{seen_digests[digest]}"
            )
        seen_digests[digest] = position
        result.append(resolved)
    return result


def _http_proxy(value: str) -> str:
    parsed = urlsplit(str(value or "").strip())
    if parsed.scheme.lower() not in {"http", "https", "socks5", "socks5h"}:
        return ""
    # The locally managed ports are HTTP + SOCKS mixed listeners. aiohttp's
    # native client supports the HTTP side without adding a second proxy stack.
    scheme = "http" if parsed.scheme.lower() in {"socks5", "socks5h"} else parsed.scheme.lower()
    return urlunsplit((scheme, parsed.netloc, "", "", ""))


def _browser_cookies(value: list[dict]) -> list[dict]:
    """Convert the encrypted browser capture back to Playwright cookies."""
    result: list[dict] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        cookie_value = str(item.get("value") or "")
        if not name or not cookie_value:
            continue
        domain = str(item.get("domain") or ".doubao.com").strip().lower()
        # Older Bridge captures normalized ``.doubao.com`` to ``doubao.com``.
        # Playwright's storage API can still read that cookie after restoring
        # it, but Chrome's page-owned Network.getCookies will not send it to
        # ``www.doubao.com``. Restore the parent-domain scope so the Bridge and
        # the actual Seedance page observe the same authenticated session.
        if domain.lstrip(".") == "doubao.com":
            domain = ".doubao.com"
        cookie = {
            "name": name,
            "value": cookie_value,
            "domain": domain,
            "path": str(item.get("path") or "/"),
            "httpOnly": bool(item.get("httpOnly", False)),
            "secure": bool(item.get("secure", True)),
        }
        raw_same_site = str(item.get("sameSite") or "").strip().lower()
        same_site = {
            "strict": "Strict",
            "lax": "Lax",
            "none": "None",
            "no_restriction": "None",
        }.get(raw_same_site, "")
        if same_site in {"Strict", "Lax", "None"}:
            cookie["sameSite"] = same_site
        try:
            expires = float(item.get("expires") or -1)
        except (TypeError, ValueError):
            expires = -1
        if expires > 0:
            cookie["expires"] = expires
        result.append(cookie)
    return result


def _video_prompt_for_ui(
    prompt: str, *, ratio: str, duration: int, reference_count: int
) -> str:
    # The current AI Creation composer owns video mode through its signed
    # ``ability_type=17`` payload and renders its own ``生成视频：`` label in the
    # submitted turn.  Older builds required that command in the typed text;
    # retaining it now produces the visible ``生成视频：生成视频：...`` duplication.
    # Keep the editor content creative-only and defensively consume any legacy
    # command prefixes already present in a stored/user prompt.
    del ratio, duration, reference_count
    # Hermes packets are intentionally line based for auditability, while the
    # current React contenteditable is a single paragraph composer. Sending
    # literal newlines through ``keyboard.type`` can make Chromium omit the
    # separator between two lines (or treat it as an editor command), so the
    # DOM no longer contains the complete signed prompt and preflight fails as
    # ``prompt_not_committed``. Collapse transport whitespace only; wording,
    # @image bindings, dialogue and motion instructions remain byte-for-byte
    # otherwise unchanged.
    base = re.sub(r"\s+", " ", str(prompt)).strip()
    command = re.compile(
        r"^(?:(?:生成\s*视频|视频生成)\s*[:：]|generate\s+video\s*:)\s*",
        flags=re.IGNORECASE,
    )
    while command.match(base):
        base = command.sub("", base, count=1).lstrip()
    if not base:
        raise ValueError("Doubao Seedance video prompt is empty")
    if len(base) > DOUBAO_VIDEO_PROMPT_MAX_CHARACTERS:
        raise ValueError(
            "Doubao Seedance video prompt exceeds the 500-character limit"
        )
    return base


async def _managed_doubao_page(context):
    """Reuse the Bridge-owned Doubao tab instead of opening a disposable tab.

    The Windows Bridge deliberately keeps one account/Profile page alive.  On
    current Doubao builds, a second CDP-created tab can remain on the AI
    Creation skeleton or be reclaimed while React is loading.  Reusing the
    managed account tab mirrors the user's working browser flow and keeps the
    page alive across submit/poll handoff.  The boolean indicates whether this
    helper had to create a fallback page and therefore owns its cleanup.
    """
    for page in list(context.pages):
        try:
            parsed = urlsplit(str(page.url or ""))
            host = str(parsed.hostname or "").lower()
            if host == "doubao.com" or host.endswith(".doubao.com"):
                return page, False
        except Exception:
            continue
    return await context.new_page(), True


def _video_editor_geometry_score(*, box: dict, viewport_height: int) -> float:
    """Rank wide editors large enough to be the media composer.

    Doubao keeps other editable controls mounted (for example the sidebar
    search and hidden ordinary-chat editors).  Selecting the first visible
    ``contenteditable`` can therefore type into a control that has nothing to
    do with Seedance.  The real desktop video composer is wide; depending on
    the current responsive experiment it can be either near the bottom or in
    the upper centre of the AI Creation page.
    """
    x = float(box.get("x") or 0)
    y = float(box.get("y") or 0)
    width = float(box.get("width") or 0)
    height = float(box.get("height") or 0)
    if (
        viewport_height <= 0
        or y < 0
        or y > viewport_height
        or width < 300
        or height < 18
    ):
        return -1
    # Width is the strongest discriminator against the narrow sidebar search;
    # y remains a tie-breaker for builds that leave an old wide editor mounted.
    return width * 10_000 + y - x * 0.01


async def _visible_video_editor(page):
    """Return the actual lower Seedance editor, never a sidebar control."""
    viewport_height = int(
        await page.evaluate(
            "() => window.innerHeight || document.documentElement.clientHeight"
        )
        or 0
    )
    candidates = page.locator(
        "[contenteditable='plaintext-only'],"
        "[contenteditable='true'],"
        "[role='textbox'],textarea"
    )
    best = None
    best_score = -1.0
    for index in range(await candidates.count()):
        candidate = candidates.nth(index)
        try:
            if not await candidate.is_visible():
                continue
            box = await candidate.bounding_box()
            if box is None:
                continue
            score = _video_editor_geometry_score(
                box=box, viewport_height=viewport_height
            )
            if score > best_score:
                best = candidate
                best_score = score
        except Exception:
            continue
    return best


async def _editor_text(editor) -> str:
    """Read the value for both textarea and contenteditable implementations."""
    tag_name = str(await editor.evaluate("element => element.tagName") or "").lower()
    if tag_name in {"textarea", "input"}:
        return str(await editor.input_value())
    return str(await editor.inner_text())


async def _wait_editor_text_committed(
    editor, expected: str, *, timeout_ms: int = 5_000
) -> None:
    """Require the complete prompt to remain committed across two reads."""
    expected_text = " ".join(str(expected).split())
    deadline = asyncio.get_running_loop().time() + max(1, timeout_ms) / 1000
    stable_reads = 0
    while asyncio.get_running_loop().time() < deadline:
        committed_text = " ".join((await _editor_text(editor)).split())
        if expected_text and expected_text in committed_text:
            stable_reads += 1
            if stable_reads >= 2:
                return
        else:
            stable_reads = 0
        await asyncio.sleep(0.15)
    raise RuntimeError("Doubao editor did not commit the complete prompt")


async def _video_composer_ready(page) -> bool:
    """Return whether the current page already exposes the real video composer."""
    try:
        # A normal numeric Chat conversation may contain assistant text saying
        # "Seedance 2.0 Mini" and still expose a wide ordinary-chat editor.
        # That is not the page-signed media composer.  Only AI Creation owns
        # the model, ratio and duration contract used by ability_type=17.
        current = urlsplit(str(page.url or ""))
        if current.path.rstrip("/") != "/chat/create-image":
            return False
        model_markers = page.get_by_text("Seedance 2.0 Mini", exact=True)
        if not await model_markers.count():
            return False
        if not any(
            [await model_markers.nth(index).is_visible() for index in range(await model_markers.count())]
        ):
            return False
        return await _visible_video_editor(page) is not None
    except Exception:
        return False


async def _wait_video_entry_surface(page, *, timeout_ms: int = 30_000) -> bool:
    """Wait for either the current composer, the new action, or the old tab."""
    deadline = asyncio.get_running_loop().time() + max(1, timeout_ms) / 1000
    while asyncio.get_running_loop().time() < deadline:
        if "security/doubao-region-ban" in str(page.url or ""):
            return False
        if await _video_composer_ready(page):
            return True
        current = urlsplit(str(page.url or ""))
        if current.path.rstrip("/") == "/chat/create-image":
            try:
                tab = page.get_by_role("tab", name="视频", exact=True)
                if await tab.count() and await tab.first.is_visible():
                    return True
            except Exception:
                pass
        await page.wait_for_timeout(500)
    return False


async def _dismiss_video_composer_overlays(page) -> list[str]:
    """Dismiss quota-free UI overlays that cover the real video tab.

    Doubao periodically mounts a desktop-app promotion after AI Creation has
    already rendered its Image/Video tabs.  The tab remains visible to
    Playwright but pointer events are intercepted by the promotion, so the
    previous helper rotated a healthy account as ``composer_unavailable``.
    Dismiss only known non-contract overlays; CAPTCHA, login and membership
    prompts remain visible and are handled by their dedicated state paths.
    """
    dismissed: list[str] = []
    for label in ("下次提醒我", "关闭"):
        candidates = page.get_by_text(label, exact=True)
        for index in range(await candidates.count()):
            item = candidates.nth(index)
            try:
                if not await item.is_visible():
                    continue
                await item.click(timeout=2_000)
                dismissed.append(label)
                break
            except Exception:
                continue
    return dismissed


async def _undo_automation_region_redirect(page) -> bool:
    """Undo only the helper's own navigation when it replaced a usable page."""
    if "security/doubao-region-ban" not in str(page.url or ""):
        return True
    try:
        await page.go_back(wait_until="domcontentloaded", timeout=30_000)
        await page.wait_for_timeout(1_500)
    except Exception:
        return False
    return "security/doubao-region-ban" not in str(page.url or "")


async def _navigate_ai_creation(page) -> None:
    """Reach any current Doubao surface that can open the video composer."""
    current = urlsplit(str(page.url or ""))
    if current.hostname and (
        current.hostname == "doubao.com" or current.hostname.endswith(".doubao.com")
    ):
        if "security/doubao-region-ban" in str(page.url or "") and not await _undo_automation_region_redirect(page):
            error = RuntimeError("Doubao is unavailable from the account network region")
            error.code = "doubao_region_restricted"
            error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
            raise error
        if await _video_composer_ready(page):
            return
        if current.path.rstrip("/") == "/chat/create-image":
            video_tab = page.get_by_role("tab", name="视频", exact=True)
            try:
                if await video_tab.count() and await video_tab.first.is_visible():
                    return
            except Exception:
                pass
        # Never click the ordinary Chat action named ``视频生成`` here. It
        # creates a text conversation that describes a video rather than a
        # Seedance media task. Enter AI Creation first; only that page may open
        # its video mode.
        ai_creation = page.get_by_text("AI 创作", exact=True)
        try:
            if await ai_creation.count() and await ai_creation.first.is_visible():
                await ai_creation.first.click(timeout=10_000)
                if await _wait_video_entry_surface(page, timeout_ms=60_000):
                    return
                if "security/doubao-region-ban" in str(page.url or ""):
                    error = RuntimeError(
                        "Doubao is unavailable from the account network region"
                    )
                    error.code = "doubao_region_restricted"
                    error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                    raise error
        except Exception:
            if "security/doubao-region-ban" in str(page.url or ""):
                error = RuntimeError(
                    "Doubao is unavailable from the account network region"
                )
                error.code = "doubao_region_restricted"
                error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                raise error
    try:
        await page.goto(
            "https://www.doubao.com/chat/",
            wait_until="domcontentloaded",
            timeout=60_000,
        )
    except Exception as exc:
        # Doubao occasionally replaces /chat/ with an account/region redirect
        # while Chromium is still waiting for the original navigation.  CDP
        # reports net::ERR_ABORTED even though the replacement document keeps
        # loading normally.  Continue only for that exact browser signal and
        # validate the resulting page below; DNS, proxy, timeout and TLS errors
        # remain hard failures.
        if "net::ERR_ABORTED" not in str(exc):
            raise
        await page.wait_for_timeout(1_000)
    if "security/doubao-region-ban" in page.url:
        error = RuntimeError(
            "Doubao is unavailable from the account network region"
        )
        error.code = "doubao_region_restricted"
        error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
        raise error
    ai_creation = page.get_by_text("AI 创作", exact=True)
    await ai_creation.wait_for(state="visible", timeout=60_000)
    await ai_creation.click(timeout=10_000)
    if not await _wait_video_entry_surface(page, timeout_ms=60_000):
        raise RuntimeError("Doubao video entry surface did not become ready")


async def _click_bottom_video_mode(page) -> bool:
    """Click the composer action, never a same-named sidebar conversation."""
    viewport_height = int(
        await page.evaluate(
            "() => window.innerHeight || document.documentElement.clientHeight"
        )
        or 0
    )
    best = None
    best_y = -1.0
    # Doubao changed this action from a real ``button`` to a clickable DIV in
    # the July composer.  Match the visible label itself and retain the strict
    # lower-viewport guard so a same-named sidebar conversation can never be
    # selected by accident.
    candidates = page.get_by_text("视频生成", exact=True)
    for index in range(await candidates.count()):
        candidate = candidates.nth(index)
        try:
            if not await candidate.is_visible():
                continue
            box = await candidate.bounding_box()
            if box is None or float(box["y"]) <= viewport_height * 0.55:
                continue
            if float(box["y"]) > best_y:
                best = candidate
                best_y = float(box["y"])
        except Exception:
            continue
    if best is None:
        return False
    await best.click(timeout=5_000)
    return True


async def _open_ai_video_composer(page) -> None:
    """Select the current AI Creation video composer.

    Doubao moved real Seedance submission out of the ordinary chat action bar.
    The old ``视频生成`` chat chip now asks the chat model to *describe* a video
    prompt and can create a durable-looking text conversation without starting
    a media task.  The AI Creation page owns the model, ratio and duration
    controls and is therefore the only supported submission surface here.
    """
    # A non-contract desktop-app promotion can cover the Video tab while all
    # underlying controls remain visible. Remove it before checking or
    # clicking the composer so a healthy Profile is not rotated.
    await _dismiss_video_composer_overlays(page)
    # The production preflight intentionally leaves the managed Profile on
    # the ready video composer.  Clicking its already-selected tab again can
    # make the current Doubao React build unmount the editor while keeping the
    # model button visible.  Reuse that ready state instead of toggling it.
    if await _video_composer_ready(page):
        return
    current = urlsplit(str(page.url or ""))
    if current.path.rstrip("/") != "/chat/create-image":
        raise RuntimeError("Doubao AI Creation video composer is not active")
    video_tab = page.get_by_role("tab", name="视频", exact=True)
    try:
        if await video_tab.count() and await video_tab.first.is_visible():
            await video_tab.first.click(timeout=10_000)
        elif not await _click_bottom_video_mode(page):
            raise RuntimeError("Doubao video composer entry is unavailable")
    except Exception as exc:
        raise RuntimeError("Doubao video composer entry is unavailable") from exc
    for _ in range(60):
        if await _video_composer_ready(page):
            return
        await page.wait_for_timeout(500)
    raise RuntimeError("Doubao video composer did not become ready [stage=mode]")


async def _probe_video_in_browser(*, browser_cdp_url: str) -> dict:
    """Verify that one managed Profile can actually open Seedance.

    A valid Doubao cookie is not proof that the account has the AI Creation
    surface.  This probe drives the real video tab and its model/configuration
    controls without entering a prompt or pressing Send, so it consumes no
    generation quota and cannot create a duplicate task.
    """
    endpoint = str(browser_cdp_url or "").strip()
    if not endpoint.startswith("http://127.0.0.1:"):
        raise RuntimeError("managed Doubao browser endpoint is unavailable")
    async with async_playwright() as playwright:
        browser = None
        last_connect_error: Exception | None = None
        for _ in range(90):
            try:
                browser = await playwright.chromium.connect_over_cdp(
                    endpoint, timeout=5_000
                )
                break
            except Exception as exc:
                last_connect_error = exc
                await asyncio.sleep(1)
        if browser is None:
            raise RuntimeError(
                "managed Doubao browser did not become ready"
            ) from last_connect_error
        if not browser.contexts:
            raise RuntimeError("managed Doubao browser has no context")
        page, owns_page = await _managed_doubao_page(browser.contexts[0])
        await page.set_viewport_size({"width": 1920, "height": 1200})
        try:
            await _navigate_ai_creation(page)
            await page.wait_for_timeout(2_000)
            if "security/doubao-region-ban" in page.url:
                error = RuntimeError(
                    "Doubao is unavailable from the account network region"
                )
                error.code = "doubao_region_restricted"
                error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                raise error
            if await page.locator("iframe[src*='verifycenter/captcha']").count():
                raise DoubaoRateLimitError(710022004, "verification required")
            await _open_ai_video_composer(page)
            visible_editor = None
            for _ in range(30):
                if await page.locator("iframe[src*='verifycenter/captcha']").count():
                    raise DoubaoRateLimitError(710022004, "verification required")
                visible_editor = await _visible_video_editor(page)
                if visible_editor is not None:
                    break
                await page.wait_for_timeout(1_000)
            if visible_editor is None:
                raise RuntimeError("Doubao video composer did not become ready")
            # The default config control is part of the same React capability
            # boundary as submission.  Seeing only a text editor is not enough.
            config = page.locator("button").filter(has_text="s").last
            await config.wait_for(state="visible", timeout=10_000)
            return {
                "status": "capable",
                "model": "seedance_v2.0_mini",
                "reference_images": 10,
            }
        finally:
            if owns_page:
                try:
                    await page.close()
                except Exception:
                    pass


async def _restore_browser_session(
    *, browser_cdp_url: str, raw_cookies: list[dict]
) -> dict:
    """Rehydrate one Bridge-owned Chrome Profile from encrypted pool state.

    The Windows Bridge intentionally starts a clean browser process for an
    exact production generation.  Chrome can lose its persisted cookie jar
    across that stop/start boundary even though GMV still owns a valid,
    encrypted-at-rest session capture.  Restore only that capture into the
    already leased Profile, then let the Bridge perform the authoritative page
    check.  Cookie values remain stdin-only and are never returned or logged.
    """

    endpoint = str(browser_cdp_url or "").strip()
    if not endpoint.startswith("http://127.0.0.1:"):
        raise RuntimeError("managed Doubao browser endpoint is unavailable")
    cookies = _browser_cookies(raw_cookies)
    if not any(
        str(item.get("name") or "") in {"sessionid", "sessionid_ss", "sid_tt"}
        for item in cookies
    ):
        raise ValueError("browser session has no restorable Doubao session cookie")

    async with async_playwright() as playwright:
        browser = None
        last_connect_error: Exception | None = None
        for _ in range(30):
            try:
                browser = await playwright.chromium.connect_over_cdp(
                    endpoint, timeout=5_000
                )
                break
            except Exception as exc:
                last_connect_error = exc
                await asyncio.sleep(0.5)
        if browser is None:
            raise RuntimeError(
                "managed Doubao browser did not become ready"
            ) from last_connect_error
        if not browser.contexts:
            raise RuntimeError("managed Doubao browser has no context")

        context = browser.contexts[0]
        await context.add_cookies(cookies)
        page, owns_page = await _managed_doubao_page(context)
        try:
            await page.goto(
                DOUBAO_AI_CREATE_URL,
                wait_until="domcontentloaded",
                timeout=60_000,
            )
            await page.wait_for_timeout(1_000)
            if "security/doubao-region-ban" in str(page.url or ""):
                error = RuntimeError(
                    "Doubao is unavailable from the account network region"
                )
                error.code = "doubao_region_restricted"
                error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                raise error
            restored = await context.cookies(["https://www.doubao.com/"])
            if not any(
                str(item.get("name") or "")
                in {"sessionid", "sessionid_ss", "sid_tt"}
                and str(item.get("value") or "")
                for item in restored
            ):
                raise RuntimeError("Doubao browser session restore did not persist")
            return {"status": "restored"}
        finally:
            if owns_page:
                try:
                    await page.close()
                except Exception:
                    pass


async def _prepare_manual_video_challenge(
    *, browser_cdp_url: str, prompt: str, ratio: str, duration: int
) -> dict:
    """Leave the real Seedance composer ready for the operator to submit."""
    endpoint = str(browser_cdp_url or "").strip()
    if not endpoint.startswith("http://127.0.0.1:"):
        raise RuntimeError("managed Doubao browser endpoint is unavailable")
    prepared = False
    async with async_playwright() as playwright:
        browser = None
        last_connect_error: Exception | None = None
        for _ in range(90):
            try:
                browser = await playwright.chromium.connect_over_cdp(
                    endpoint, timeout=5_000
                )
                break
            except Exception as exc:
                last_connect_error = exc
                await asyncio.sleep(1)
        if browser is None:
            raise RuntimeError(
                "managed Doubao browser did not become ready"
            ) from last_connect_error
        if not browser.contexts:
            raise RuntimeError("managed Doubao browser has no context")
        page, owns_page = await _managed_doubao_page(browser.contexts[0])
        await page.set_viewport_size({"width": 1920, "height": 1200})
        try:
            await _navigate_ai_creation(page)
            await page.wait_for_timeout(2_000)
            if "security/doubao-region-ban" in str(page.url or ""):
                error = RuntimeError(
                    "Doubao is unavailable from the account network region"
                )
                error.code = "doubao_region_restricted"
                error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                raise error
            if await page.locator("iframe[src*='verifycenter/captcha']").count():
                raise DoubaoRateLimitError(710022004, "verification required")
            await _open_ai_video_composer(page)
            await _configure_ai_video(page, ratio=ratio, duration=duration)
            editor = None
            for _ in range(30):
                if await page.locator("iframe[src*='verifycenter/captcha']").count():
                    raise DoubaoRateLimitError(710022004, "verification required")
                editor = await _visible_video_editor(page)
                if editor is not None:
                    break
                await page.wait_for_timeout(1_000)
            if editor is None:
                raise RuntimeError("Doubao video composer did not become ready")
            visible_prompt = _video_prompt_for_ui(
                prompt,
                ratio=ratio,
                duration=duration,
                reference_count=0,
            )
            await editor.click()
            await page.keyboard.press("Control+A")
            await page.keyboard.press("Backspace")
            await page.keyboard.type(visible_prompt, delay=12)
            await _wait_editor_text_committed(editor, visible_prompt)
            await page.wait_for_timeout(500)
            send_button = await _composer_send_button(page, editor)
            if send_button is None:
                raise RuntimeError("Doubao video composer send control is unavailable")
            await editor.click()
            prepared = True
            return {
                "status": "ready_to_submit",
                "model": "seedance_v2.0_mini",
                "ratio": ratio,
                "duration": int(duration),
            }
        finally:
            # The Bridge owns this visible page. Keep a successfully prepared
            # composer open so the operator can click Send and solve CAPTCHA.
            if owns_page and not prepared:
                try:
                    await page.close()
                except Exception:
                    pass


async def _configure_ai_video(page, *, ratio: str, duration: int) -> None:
    """Drive the live ratio/duration controls and verify their final label."""
    # Reused Profiles persist their last successful media configuration.
    # Opening the same configuration popover again is not idempotent in the
    # current Doubao build: the button can remain visible while its slider
    # subtree is intentionally not remounted.  If the signed target is already
    # visible, preserve that proven React state instead of toggling it.
    exact_config = (
        page.locator("button")
        .filter(has_text=ratio)
        .filter(has_text=f"{int(duration)}s")
        .last
    )
    try:
        if await exact_config.count() and await exact_config.is_visible():
            return
    except Exception:
        pass
    # The control persists the account's last selection.  A fresh Profile may
    # show ``自动 · 5s`` while a reused Profile shows ``9:16 · 4s``.  Requiring
    # the word ``自动`` therefore breaks every task after the first explicit
    # configuration even though the same composer remains healthy.
    config = (
        page.locator("button")
        .filter(has_text=re.compile(r"(?:自动|9:16|16:9|1:1).*?\d{1,2}s"))
        .last
    )
    try:
        await config.wait_for(state="visible", timeout=30_000)
        await config.click(timeout=10_000)
        slider = page.get_by_role("slider").last
        await slider.wait_for(state="visible", timeout=10_000)
    except Exception as exc:
        raise RuntimeError(
            "Doubao video composer did not become ready "
            "[stage=configuration_controls]"
        ) from exc
    # Focusing the thumb without first clicking is racy on the current React
    # build: choosing a ratio can remount the whole popover. Configure duration
    # first, with real pointer/key events, then reopen the stable ratio menu.
    await slider.click(timeout=10_000)
    await page.keyboard.press("Home")
    for _ in range(_duration_slider_index(duration)):
        await page.keyboard.press("ArrowRight")
    await page.keyboard.press("Escape")
    await page.wait_for_timeout(300)

    duration_config = (
        page.locator("button")
        .filter(has_text=f"{int(duration)}s")
        .filter(has_text=re.compile(r"自动|9:16|16:9|1:1"))
        .last
    )
    await duration_config.wait_for(state="visible", timeout=10_000)
    await duration_config.click(timeout=10_000)
    await page.get_by_role("button", name=ratio, exact=True).click(timeout=10_000)
    await page.wait_for_timeout(300)
    final_config = (
        page.locator("button")
        .filter(has_text=ratio)
        .filter(has_text=f"{int(duration)}s")
        .last
    )
    await final_config.wait_for(state="visible", timeout=10_000)


def _send_button_geometry_matches(
    *, editor_box: dict, button_box: dict, text: str, disabled: bool
) -> bool:
    """Recognize the icon-only send control in the current composer."""
    if disabled or str(text or "").strip():
        return False
    editor_x = float(editor_box.get("x") or 0)
    editor_y = float(editor_box.get("y") or 0)
    editor_width = float(editor_box.get("width") or 0)
    editor_height = float(editor_box.get("height") or 0)
    button_x = float(button_box.get("x") or 0)
    button_y = float(button_box.get("y") or 0)
    return bool(
        editor_width > 0
        and editor_height > 0
        and button_x >= editor_x + editor_width * 0.78
        and editor_y - 16 <= button_y <= editor_y + editor_height + 64
    )


async def _composer_send_button(page, editor):
    # Preserve compatibility with the former composer first.
    legacy = page.locator("#flow-end-msg-send")
    for index in range(await legacy.count()):
        candidate = legacy.nth(index)
        if await candidate.is_visible() and not await candidate.is_disabled():
            return candidate
    editor_box = await editor.bounding_box()
    if editor_box is None:
        return None
    matches: list[tuple[float, object]] = []
    buttons = page.locator("button")
    for index in range(await buttons.count()):
        candidate = buttons.nth(index)
        try:
            if not await candidate.is_visible():
                continue
            box = await candidate.bounding_box()
            if box is None:
                continue
            text = " ".join((await candidate.inner_text()).split())
            disabled = await candidate.is_disabled() or str(
                await candidate.get_attribute("aria-disabled") or ""
            ).lower() == "true"
            if _send_button_geometry_matches(
                editor_box=editor_box,
                button_box=box,
                text=text,
                disabled=disabled,
            ):
                matches.append((float(box["x"]), candidate))
        except Exception:
            continue
    return max(matches, key=lambda item: item[0])[1] if matches else None


async def _submit_video_composer(editor, *, send_button=None) -> None:
    """Submit through the real composer action, with a bounded key fallback.

    The non-headless managed Profile now follows the same path as the user's
    working browser: click the visible blue send control.  Enter is retained
    only as a fallback when the caller has observed that the click emitted no
    request at all.  The request future in the caller is the idempotency fence,
    so the fallback can never run after a page-owned video request was seen.
    """
    await editor.click()
    if send_button is not None:
        await send_button.click(timeout=5_000)
        return
    await editor.press("Enter")


def _validate_page_video_request(
    payload: dict, *, ratio: str, duration: int
) -> dict:
    """Verify a signed page-owned request without changing its body."""
    if not isinstance(payload, dict):
        raise ValueError("Doubao page request is not an object")
    ability = payload.get("chat_ability")
    if not isinstance(ability, dict) or int(ability.get("ability_type") or 0) != 17:
        raise ValueError("Doubao page did not submit video generation mode")
    raw_params = ability.get("ability_param")
    try:
        params = json.loads(raw_params) if isinstance(raw_params, str) else dict(raw_params or {})
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("Doubao page video parameters are invalid") from exc
    if (
        str(params.get("model") or "") != "seedance_v2.0_mini"
        or str(params.get("ratio") or "") != str(ratio)
        or int(params.get("duration") or 0) != int(duration)
    ):
        raise ValueError("Doubao page video parameters do not match the requested contract")
    return payload


def _submission_contract_evidence(
    payload: dict, *, ratio: str, duration: int, reference_count: int
) -> dict:
    """Return bounded, non-secret proof of the page-owned video request.

    A conversation can later contain only assistant prose even when the web
    page really emitted a Seedance request.  Persisting this attestation lets
    GMV distinguish an entry/composer regression from an account-side
    downgrade without storing the signed body or the user's prompt.
    """
    _validate_page_video_request(payload, ratio=ratio, duration=duration)
    ability = payload["chat_ability"]
    raw_params = ability.get("ability_param")
    params = json.loads(raw_params) if isinstance(raw_params, str) else dict(raw_params or {})
    return {
        "surface": "ai_creation",
        "ability_type": 17,
        "model": str(params.get("model") or ""),
        "ratio": str(params.get("ratio") or ""),
        "duration": int(params.get("duration") or 0),
        "reference_count": max(0, min(10, int(reference_count))),
    }


def _with_submission_contract(
    result: VideoGenerationResult, evidence: dict | None
) -> VideoGenerationResult:
    result.submission_contract = dict(evidence or {})
    return result


def _payload_contains_text(value: object, needle: str, *, depth: int = 0) -> bool:
    if depth > 12:
        return False
    if isinstance(value, str):
        if value == needle or needle in value:
            return True
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                return _payload_contains_text(
                    json.loads(stripped), needle, depth=depth + 1
                )
            except json.JSONDecodeError:
                return False
        return False
    if isinstance(value, dict):
        return any(
            _payload_contains_text(item, needle, depth=depth + 1)
            for item in value.values()
        )
    if isinstance(value, list):
        return any(
            _payload_contains_text(item, needle, depth=depth + 1)
            for item in value
        )
    return False


def _duration_slider_index(duration: int) -> int:
    value = int(duration)
    if value < 4 or value > 15:
        raise ValueError("Doubao video duration is outside the web control range")
    return value - 4


def _parse_current_video_response(
    raw: str, *, prompt: str, duration: int
) -> VideoGenerationResult:
    result = VideoGenerationResult(prompt=prompt)
    events: list[dict] = []
    for block in str(raw or "").split("\n\n"):
        event_name = ""
        data_text = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_text = line[5:].strip()
        if not data_text:
            continue
        try:
            data = json.loads(data_text)
        except json.JSONDecodeError:
            continue
        events.append({"event": event_name, "data": data})
        for value in _walk_json_values(data):
            if not isinstance(value, dict):
                continue
            if not result.conversation_id:
                conversation_id = str(value.get("conversation_id") or "").strip()
                if conversation_id and conversation_id != "0":
                    result.conversation_id = conversation_id
            video_url = str(value.get("video_url") or "").strip()
            if not video_url:
                candidate = str(value.get("url") or "").strip()
                if candidate.startswith("https://") and any(
                    marker in candidate.lower() for marker in (".mp4", "video")
                ):
                    video_url = candidate
            if video_url and not any(v.video_url == video_url for v in result.videos):
                result.videos.append(GeneratedVideo(
                    video_url=video_url,
                    cover_url=str(value.get("cover_url") or ""),
                    width=int(value.get("width") or 0),
                    height=int(value.get("height") or 0),
                    duration=float(value.get("duration") or duration),
                ))
    if not result.videos:
        _raise_if_video_response_rejected(events)
    if not result.videos and not result.conversation_id:
        event_types: set[str] = set()
        content_types: set[str] = set()
        response_codes: set[str] = set()
        keys: set[str] = set()
        for event in events:
            for value in _walk_json_values(event.get("data")):
                if not isinstance(value, dict):
                    continue
                keys.update(str(key) for key in value.keys())
                if value.get("event_type") is not None:
                    event_types.add(str(value.get("event_type")))
                if value.get("content_type") is not None:
                    content_types.add(str(value.get("content_type")))
                for code_key in ("code", "error_code", "status_code"):
                    code = value.get(code_key)
                    if isinstance(code, (int, float)) or (
                        isinstance(code, str) and code.strip().isdigit()
                    ):
                        response_codes.add(f"{code_key}:{code}")
        raise RuntimeError(
            "Doubao accepted no durable conversation id; diagnostic="
            + json.dumps(
                {
                    "event_count": len(events),
                    "event_names": sorted(
                        str(event.get("event") or "") for event in events
                    ),
                    "event_types": sorted(event_types),
                    "content_types": sorted(content_types),
                    "response_codes": sorted(response_codes),
                    "keys": sorted(keys)[:80],
                },
                ensure_ascii=True,
                separators=(",", ":"),
            )
        )
    return result


async def _wait_for_remote_video_start(
    *,
    client: DoubaoChatClient,
    page,
    result: VideoGenerationResult,
    attempts: int = 12,
    interval_ms: int = 5_000,
) -> VideoGenerationResult:
    """Observe the managed page briefly, then preserve the remote identity.

    Doubao acknowledges a newly created conversation before the browser has
    finished advancing the AI Creation turn into media generation.  Closing
    the Bridge-owned Chrome immediately after that acknowledgement can leave a
    permanent two-message conversation with no ``video_model``.  This helper
    observes the same Profile only for the caller-configured short window; the
    backend keeps the Profile alive independently for a bounded grace period
    while its asynchronous poller owns the accepted conversation.

    A numeric ``/chat/{conversation_id}`` URL is already a durable provider
    acknowledgement.  Doubao can legitimately leave that conversation as a
    two-message shell for longer than this warm-up window while Seedance is
    queued.  Do not turn that slow acknowledgement into
    ``doubao_submit_unconfirmed``: doing so releases the account and submits
    the same logical video through another Profile.  The asynchronous poller
    owns the longer silent-conversation timeout and can classify a genuinely
    empty turn without losing or duplicating an accepted generation.
    """
    if result.videos or not result.conversation_id:
        return result
    current = result
    for _ in range(max(1, int(attempts))):
        await page.wait_for_timeout(max(250, int(interval_ms)))
        current = await client.fetch_generated_videos(result.conversation_id)
        if current.videos:
            return current
        progress = _poll_progress_diagnostic(client.last_video_raw)
        if str(progress.get("state") or "") != "silent_conversation":
            return current
    return current


async def _wait_for_page_owned_submit_outcome(
    *, submitted_request, page, prompt: str, timeout_seconds: int = 90
):
    """Wait for one submit acknowledgement without ignoring page risk state.

    Seedance can mount its CAPTCHA immediately after the signed request leaves
    the page while the HTTP response remains pending for more than a minute.
    Waiting only on ``request.response()`` made every rejected account occupy a
    browser worker for the full response timeout.  Observe the response, the
    durable numeric chat redirect and terminal page-owned risk signals in one
    bounded loop.  A numeric chat remains the idempotent acknowledgement; a
    CAPTCHA before that boundary is safe to rotate without resubmitting the
    same account.
    """

    response_task = asyncio.create_task(submitted_request.response())
    deadline = asyncio.get_running_loop().time() + max(1, int(timeout_seconds))
    try:
        while asyncio.get_running_loop().time() < deadline:
            if response_task.done():
                return response_task.result()
            pending_result = _page_owned_pending_result(page, prompt=prompt)
            if pending_result is not None:
                return pending_result
            if "security/doubao-region-ban" in str(page.url or ""):
                error = RuntimeError(
                    "Doubao is unavailable from the account network region"
                )
                error.code = "doubao_region_restricted"
                error.public_message = (
                    "当前豆包账号的固定网络出口不支持视频生成。"
                )
                raise error
            if await page.locator(
                "iframe[src*='verifycenter/captcha']"
            ).count():
                raise DoubaoRateLimitError(710022004, "verification required")
            await page.wait_for_timeout(250)
        return None
    finally:
        if not response_task.done():
            response_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await response_task


async def _submit_video_in_browser(
    *,
    raw_cookies: list[dict],
    fingerprint: dict,
    device_params: dict,
    proxy_url: str,
    client: DoubaoChatClient,
    prompt: str,
    ratio: str,
    duration: int,
    reference_paths: list[Path],
    browser_cdp_url: str,
    post_submit_observe_seconds: int = 5,
) -> VideoGenerationResult:
    """Submit through Doubao's real video composer.

    Doubao binds the video-mode request to React composer state in addition to
    the signed URL.  Replaying a hand-built ``fetch`` from the same page can
    therefore pass HTTP and still fail risk control with 710022002.  Driving
    the actual controls preserves the page-owned model, ratio, duration,
    attachment ordering and request signature as one atomic browser action.
    """
    del raw_cookies, fingerprint, device_params, proxy_url
    endpoint = str(browser_cdp_url or "").strip()
    if not endpoint.startswith("http://127.0.0.1:"):
        raise RuntimeError("managed Doubao browser endpoint is unavailable")
    async with async_playwright() as playwright:
        browser = None
        last_connect_error: Exception | None = None
        for _ in range(90):
            try:
                browser = await playwright.chromium.connect_over_cdp(
                    endpoint, timeout=5_000
                )
                break
            except Exception as exc:
                last_connect_error = exc
                await asyncio.sleep(1)
        if browser is None:
            raise RuntimeError(
                "managed Doubao browser did not become ready"
            ) from last_connect_error
        if not browser.contexts:
            raise RuntimeError("managed Doubao browser has no context")
        context = browser.contexts[0]
        page, owns_page = await _managed_doubao_page(context)
        request_observer = None
        await page.set_viewport_size({"width": 1920, "height": 1200})
        try:
            # Production preflight has just opened and verified this exact
            # Bridge-owned composer.  Reuse that live React tree.  Reloading it
            # here creates a deceptive half-ready state: editor text and the
            # blue arrow render before the submit handler is rebound, so both
            # pointer and Enter events become no-ops.  Navigation below remains
            # idempotent and handles a genuinely different page without
            # discarding the verified composer instance.
            await _navigate_ai_creation(page)
            await page.wait_for_timeout(2_000)
            if "security/doubao-region-ban" in page.url:
                error = RuntimeError("Doubao is unavailable from the account network region")
                error.code = "doubao_region_restricted"
                error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                raise error
            if await page.locator("iframe[src*='verifycenter/captcha']").count():
                raise DoubaoRateLimitError(710022004, "verification required")

            await _open_ai_video_composer(page)

            # The request signature is page-owned and may cover the serialized
            # body. Configure the real controls before typing/submitting so the
            # React composer signs the requested model, ratio and duration.
            # Rewriting post_data in Playwright after signing caused upstream
            # risk code 710022002 even though the same Profile worked manually.
            await _configure_ai_video(page, ratio=ratio, duration=duration)

            editor = None
            for _ in range(60):
                if "security/doubao-region-ban" in page.url:
                    error = RuntimeError(
                        "Doubao is unavailable from the account network region"
                    )
                    error.code = "doubao_region_restricted"
                    error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                    raise error
                if await page.locator("iframe[src*='verifycenter/captcha']").count():
                    raise DoubaoRateLimitError(710022004, "verification required")
                for label in ("下次提醒我", "关闭"):
                    dismiss = page.get_by_text(label, exact=True)
                    try:
                        for index in range(await dismiss.count()):
                            item = dismiss.nth(index)
                            if await item.is_visible():
                                await item.click(timeout=2_000)
                                break
                    except Exception:
                        pass
                editor = await _visible_video_editor(page)
                if editor is not None:
                    break
                await page.wait_for_timeout(1_000)
            if editor is None:
                raise RuntimeError(
                    "Doubao video composer did not become ready [stage=editor]"
                )

            if reference_paths:
                # Uploading references remounts Doubao's React composer.  If
                # text is entered first, the new editor is empty while the old
                # Locator still looks valid; clicking Send then emits no video
                # request.  Mirror the verified manual flow: upload ordered
                # @imageN files first, then reacquire and fill the remounted
                # editor.
                pre_upload_url = str(page.url or "")
                file_input = page.locator("input[type='file'][multiple]").first
                await file_input.set_input_files([str(path) for path in reference_paths])
                # Reference upload creates a page-owned ``/chat/local_*``
                # draft asynchronously.  The first editor remount can appear
                # before that navigation and is replaced again afterwards.
                # Wait for the draft transition (when present) before typing;
                # otherwise the committed text disappears from the final
                # composer and Send remains disabled.
                for _ in range(60):
                    current_url = str(page.url or "")
                    if current_url != pre_upload_url and re.search(
                        r"/chat/local_[A-Za-z0-9_-]+/?$", current_url
                    ):
                        break
                    await page.wait_for_timeout(250)
                await page.wait_for_timeout(1_000)
                editor = None
                for _ in range(60):
                    editor = await _visible_video_editor(page)
                    if editor is not None:
                        break
                    await page.wait_for_timeout(500)
                if editor is None:
                    raise RuntimeError(
                        "Doubao video composer did not become ready "
                        "[stage=editor_after_upload]"
                    )

                # Reference upload remounts not only the editor but also the
                # AI Creation mode controls.  Reassert the requested mode and
                # parameters on the final React tree before typing.  This
                # mirrors the successful manual flow and prevents an uploaded
                # task from silently falling back to an ordinary chat turn.
                await _open_ai_video_composer(page)
                await _configure_ai_video(page, ratio=ratio, duration=duration)
                editor = await _visible_video_editor(page)
                if editor is None:
                    raise RuntimeError(
                        "Doubao video composer did not become ready "
                        "[stage=editor_after_upload_config]"
                    )

            visible_prompt = _video_prompt_for_ui(
                prompt,
                ratio=ratio,
                duration=duration,
                reference_count=len(reference_paths),
            )
            # Doubao's editor is React-controlled. ``fill`` changes the DOM
            # value but does not consistently advance the internal composer
            # state in compact layouts; real key events do.
            await editor.click()
            await page.keyboard.press("Control+A")
            await page.keyboard.press("Backspace")
            await page.keyboard.type(visible_prompt, delay=12)
            # The blue send control can remain enabled from a previous React
            # state before the controlled editor has committed the newly typed
            # prompt.  Clicking in that window is a visual no-op and emits no
            # request.  Verify the DOM text after any reference-upload remount,
            # then allow the controlled state a short debounce window before
            # locating/clicking Send.
            try:
                await _wait_editor_text_committed(editor, visible_prompt)
            except RuntimeError as exc:
                raise RuntimeError(
                    "Doubao video composer did not become ready "
                    "[stage=prompt_not_committed]"
                ) from exc
            await page.wait_for_timeout(1_000)
            if reference_paths:
                # The page enables Send only after every ordered reference has
                # finished its own upload/review and the prompt is committed.
                await page.locator("#flow-end-msg-send[aria-disabled='false']").wait_for(
                    state="visible", timeout=120_000
                )
            send_button = None
            for _ in range(30):
                send_button = await _composer_send_button(page, editor)
                if send_button is not None:
                    break
                await page.wait_for_timeout(1_000)
            if send_button is None:
                raise RuntimeError("Doubao video composer has no usable send control")

            request_contract = {
                "matched": False,
                "invalid": False,
                "evidence": None,
            }
            submitted_request_future = asyncio.get_running_loop().create_future()

            def observe_video_contract(request):
                if request.method != "POST" or "/chat/completion" not in request.url:
                    return
                try:
                    raw_payload = request.post_data_json
                    # Doubao serializes the controlled editor into its own
                    # content-block envelope.  Requiring the request body to
                    # contain the DOM text byte-for-byte rejects a real video
                    # submit after the page normalizes/rebuilds those blocks.
                    # This route exists only for the short Enter-submit window;
                    # ability_type=17 is the authoritative media boundary and
                    # Validate the page-owned media request fail-closed, but
                    # never mutate the signed payload.
                    evidence = _submission_contract_evidence(
                        raw_payload,
                        ratio=ratio,
                        duration=duration,
                        reference_count=len(reference_paths),
                    )
                except Exception:
                    request_contract["invalid"] = True
                    return
                request_contract["matched"] = True
                request_contract["evidence"] = evidence
                if not submitted_request_future.done():
                    submitted_request_future.set_result(request)

            # Observe the page-owned request passively.  Playwright routing
            # enables Chromium's Fetch interception domain even when a handler
            # ultimately calls ``continue_()``.  Doubao binds this request to
            # short-lived browser signatures and risk-control context; putting
            # the native request through an interception/replay boundary makes
            # the automated path differ from a successful manual submission
            # and can produce STREAM_ERROR 710022002.  A request listener keeps
            # the idempotency fence and contract evidence without modifying,
            # delaying, aborting, or reissuing the signed request.
            page.on("request", observe_video_contract)
            request_observer = observe_video_contract

            try:
                await _submit_video_composer(editor, send_button=send_button)
                try:
                    submitted_request = await asyncio.wait_for(
                        asyncio.shield(submitted_request_future), timeout=4
                    )
                except TimeoutError:
                    # A stale ratio slider/error popover can survive visually
                    # after it has closed and keep intercepting Enter.  The
                    # route future is our no-duplicate fence: only when no
                    # video request was observed at all may we dismiss residual
                    # layers, refocus, and trigger one bounded retry.
                    await page.keyboard.press("Escape")
                    await page.keyboard.press("Escape")
                    await page.wait_for_timeout(300)
                    await _submit_video_composer(editor)
                    submitted_request = await asyncio.wait_for(
                        asyncio.shield(submitted_request_future), timeout=26
                    )
            except Exception:
                if await page.locator("iframe[src*='verifycenter/captcha']").count():
                    raise DoubaoRateLimitError(710022004, "verification required")
                if "security/doubao-region-ban" in page.url:
                    error = RuntimeError(
                        "Doubao is unavailable from the account network region"
                    )
                    error.code = "doubao_region_restricted"
                    error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                    raise error
                if request_contract["invalid"]:
                    raise RuntimeError(
                        "Doubao video composer did not become ready "
                        "[stage=request_contract_invalid]"
                    )
                if request_contract["matched"]:
                    pending_result = _page_owned_pending_result(page, prompt=prompt)
                    if pending_result is not None:
                        return _with_submission_contract(
                            pending_result, request_contract["evidence"]
                        )
                    error = RuntimeError(
                        "Doubao accepted a page-owned video request but returned no durable acknowledgement"
                    )
                    error.code = "doubao_submit_unconfirmed"
                    error.public_message = (
                        "豆包未返回可确认的任务编号；为避免重复生成，当前请求已停止自动换号。"
                    )
                    raise error
                raise RuntimeError(
                    "Doubao video composer did not become ready "
                    "[stage=request_not_observed]"
                )
            if request_contract["invalid"] or not request_contract["matched"]:
                raise RuntimeError(
                    "Doubao video composer did not become ready "
                    "[stage=response_contract_invalid]"
                )
            # Request observation is the durable no-duplicate boundary.  The
            # Seedance SSE response may start well after the click; waiting for
            # a response event as the first signal incorrectly classified a
            # slow upstream as an unsent request and allowed account rotation.
            response = await _wait_for_page_owned_submit_outcome(
                submitted_request=submitted_request,
                page=page,
                prompt=prompt,
                timeout_seconds=90,
            )
            if isinstance(response, VideoGenerationResult):
                return _with_submission_contract(
                    response, request_contract["evidence"]
                )
            if response is None:
                pending_result = _page_owned_pending_result(page, prompt=prompt)
                if pending_result is not None:
                    return _with_submission_contract(
                        pending_result, request_contract["evidence"]
                    )
                error = RuntimeError(
                    "Doubao accepted a page-owned video request but returned no "
                    "durable acknowledgement"
                )
                error.code = "doubao_submit_unconfirmed"
                error.public_message = (
                    "豆包已接收请求但尚未返回任务编号；为避免重复生成，"
                    "当前请求已停止自动换号。"
                )
                raise error
            raw_response = await asyncio.wait_for(response.text(), timeout=120)
            if int(response.status or 0) != 200:
                raise RuntimeError(f"Doubao browser submit failed ({response.status})")
            await page.wait_for_timeout(500)
            if await page.locator("iframe[src*='verifycenter/captcha']").count():
                raise DoubaoRateLimitError(710022004, "verification required")
            if "security/doubao-region-ban" in page.url:
                error = RuntimeError("Doubao is unavailable from the account network region")
                error.code = "doubao_region_restricted"
                error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"
                raise error
            try:
                result = _parse_current_video_response(
                    raw_response,
                    prompt=prompt,
                    duration=duration,
                )
            except RuntimeError:
                # A successful page navigation is a durable provider-owned
                # acknowledgement even when the streamed response is delayed,
                # truncated, or changes shape.  Preserve that identity and let
                # the asynchronous poller resolve the media instead of sending
                # the paid request again through another account.
                result = _page_owned_pending_result(page, prompt=prompt)
                if result is None:
                    raise
            result = await _wait_for_remote_video_start(
                client=client,
                page=page,
                result=result,
                attempts=max(1, min(15, int(post_submit_observe_seconds))),
                interval_ms=1_000,
            )
            return _with_submission_contract(
                result, request_contract["evidence"]
            )
        finally:
            if request_observer is not None:
                try:
                    page.remove_listener("request", request_observer)
                except Exception:
                    pass
            if owns_page:
                try:
                    await page.close()
                except Exception:
                    pass


async def _run(payload: dict) -> dict:
    raw_cookies = payload.get("cookies") if isinstance(payload.get("cookies"), list) else []
    cookies = {
        str(item.get("name") or ""): str(item.get("value") or "")
        for item in raw_cookies
        if isinstance(item, dict) and item.get("name") and item.get("value")
    }
    if not cookies.get("sessionid") and not cookies.get("sessionid_ss"):
        raise ValueError("browser session has no Doubao session cookie")
    params = payload.get("device_params") if isinstance(payload.get("device_params"), dict) else {}
    fingerprint = (
        payload.get("fingerprint")
        if isinstance(payload.get("fingerprint"), dict)
        else {}
    )
    action = str(payload.get("action") or "generate").strip().lower()
    prompt = str(payload.get("prompt") or "").strip()
    duration = max(4, min(15, int(payload.get("duration") or 4)))
    ratio = str(payload.get("ratio") or "9:16").strip()
    reference_paths = _reference_paths(payload.get("reference_paths"))
    post_submit_observe_seconds = max(
        1,
        min(15, int(payload.get("post_submit_observe_seconds") or 5)),
    )
    if action in {"generate", "submit"} and (
        not prompt or len(prompt) > 2000 or ratio not in {"9:16", "16:9", "1:1"}
    ):
        raise ValueError("invalid bounded generation request")
    if action == "manual_video_challenge" and (not prompt or len(prompt) > 495):
        raise ValueError("invalid manual verification request")
    if action not in {
        "generate",
        "submit",
        "poll",
        "auth_probe",
        "restore_session",
        "probe",
        "manual_video_challenge",
    }:
        raise ValueError("unsupported helper action")

    client = DoubaoChatClient(
        cookies=cookies,
        ms_token=str(cookies.get("msToken") or ""),
        device_id=str(params.get("device_id") or "714003710229497"),
        web_id=str(params.get("web_id") or "7604137868021548590"),
        fp=str(params.get("fp") or "verify_mlcfw5f7_TPq0YmFD_NrsC_4RuQ_BJPg_M5W7i58I7wV0"),
        timeout_seconds=180,
        captcha_handler=None,
        max_captcha_retries=0,
        proxy_url=_http_proxy(str(payload.get("proxy_url") or "")),
    )
    async with client:
        if action == "restore_session":
            return await _restore_browser_session(
                browser_cdp_url=str(payload.get("browser_cdp_url") or ""),
                raw_cookies=raw_cookies,
            )
        if action == "manual_video_challenge":
            return await _prepare_manual_video_challenge(
                browser_cdp_url=str(payload.get("browser_cdp_url") or ""),
                prompt=prompt,
                ratio=ratio,
                duration=duration,
            )
        if action == "probe":
            return await _probe_video_in_browser(
                browser_cdp_url=str(payload.get("browser_cdp_url") or "")
            )
        if action == "auth_probe":
            async with client.session.get(
                DOUBAO_ACCOUNT_INFO_URL,
                params={
                    "aid": "497858",
                    "account_sdk_source": "web",
                    "sdk_version": "2.2.11-doubao.0",
                    "device_id": str(params.get("device_id") or ""),
                    "device_platform": "web",
                },
                allow_redirects=True,
                proxy=client.proxy_url or None,
            ) as response:
                body = await response.content.read(DOUBAO_AUTH_PROBE_MAX_BYTES + 1)
                return _classify_account_info(
                    status=int(response.status),
                    url=str(response.url),
                    body=body,
                )
        if action == "poll":
            conversation_id = str(payload.get("conversation_id") or "").strip()
            if not conversation_id or len(conversation_id) > 128:
                raise ValueError("invalid conversation id")
            result = await client.fetch_generated_videos(conversation_id)
        else:
            result = await _submit_video_in_browser(
                raw_cookies=raw_cookies,
                fingerprint=fingerprint,
                device_params=params,
                proxy_url=str(payload.get("proxy_url") or ""),
                client=client,
                prompt=prompt,
                ratio=ratio,
                duration=duration,
                reference_paths=reference_paths,
                browser_cdp_url=str(payload.get("browser_cdp_url") or ""),
                post_submit_observe_seconds=post_submit_observe_seconds,
            )
            if action == "submit" and not result.videos:
                if not result.conversation_id:
                    raise RuntimeError("Doubao accepted no durable conversation id")
                return {
                    "status": "submitted",
                    "conversation_id": str(result.conversation_id),
                    "submission_contract": dict(result.submission_contract or {}),
                }
            deadline = time.monotonic() + 480
            while not result.videos and result.conversation_id and time.monotonic() < deadline:
                await asyncio.sleep(15)
                result = await client.fetch_generated_videos(result.conversation_id)
    if not result.videos:
        if action == "poll":
            return {
                "status": "pending",
                "conversation_id": str(result.conversation_id),
                "progress": _poll_progress_diagnostic(client.last_video_raw),
            }
        diagnostic = (client.last_video_diagnostics or [{}])[-1]
        raise RuntimeError(
            "Doubao accepted no retrievable Seedance result; diagnostic="
            + json.dumps(diagnostic, ensure_ascii=True, separators=(",", ":"))[:1200]
        )
    video = result.videos[0]
    if not str(video.video_url or "").startswith("https://"):
        raise RuntimeError("Doubao returned a non-HTTPS video URL")
    return {
        "status": "complete",
        "conversation_id": str(result.conversation_id or payload.get("conversation_id") or ""),
        "submission_contract": dict(result.submission_contract or {}),
        "video_url": str(video.video_url),
        "width": int(video.width or 0),
        "height": int(video.height or 0),
        "duration": float(video.duration or duration),
    }


def main() -> int:
    try:
        raw = sys.stdin.buffer.read(128 * 1024 + 1)
        if len(raw) > 128 * 1024:
            raise ValueError("request context is too large")
        payload = json.loads(raw.decode("utf-8"))
        result = asyncio.run(_run(payload))
    except DoubaoRateLimitError as exc:
        result = _risk_result(exc)
    except Exception as exc:  # redacted diagnostic, never echo cookies or payload
        result = _failure_result(exc)
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0 if result.get("status") == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
